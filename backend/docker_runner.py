"""
Docker-First Isolated Engine Runner for 3D MedSeg Hub.

Reuses the exact protocol-v1 NDJSON stdin/stdout protocol of `worker_runner.py`
inside per-engine Docker containers (`totalseg`, `cads`, `monai`, `nnunet`),
ensuring zero reliance on host Conda/Python/CUDA/sibling source directories.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional, Tuple

from engines.base import ProgressCallback

PROTOCOL_VERSION = 1

DEFAULT_ENGINE_IMAGES: Dict[str, str] = {
    "totalsegmentator": "medseg-hub-totalseg:v2.1.0",
    "cads": "medseg-hub-cads:v2.1.0",
    "monai": "medseg-hub-monai:v2.1.0",
    "custom_nnunet": "medseg-hub-nnunet:v2.1.0",
}

ENGINE_DOCKERFILES: Dict[str, str] = {
    "totalsegmentator": "docker/Dockerfile.totalseg",
    "cads": "docker/Dockerfile.cads",
    "monai": "docker/Dockerfile.monai",
    "custom_nnunet": "docker/Dockerfile.nnunet",
}


def find_docker_binary(docker_bin: Optional[str] = None) -> Optional[str]:
    """Locate docker CLI binary (PATH + standard Windows Docker Desktop install path)."""
    if docker_bin:
        p = Path(docker_bin)
        if p.exists() and p.is_file():
            return str(p)
        found = shutil.which(docker_bin)
        if found:
            return found
        return None

    found = shutil.which("docker")
    if found:
        return found
    if os.name == "nt":
        for cand in (
            r"C:\Program Files\Docker\Docker\resources\bin\docker.exe",
            r"C:\ProgramData\DockerDesktop\version-bin\docker.exe",
        ):
            if Path(cand).is_file():
                return cand
    return None


def resolve_engine_image(engine_id: str, app_config: Optional[Dict[str, Any]] = None) -> str:
    """Resolve full image name (with optional registry_prefix) for an engine."""
    dcfg = (app_config or {}).get("docker") or {}
    images = dcfg.get("images") or {}
    img = str(images.get(engine_id) or DEFAULT_ENGINE_IMAGES.get(engine_id, "medseg-hub-base:v2.1.0"))
    prefix = str(dcfg.get("registry_prefix") or "").strip().rstrip("/")
    if prefix and "/" not in img.split(":", 1)[0]:
        return f"{prefix}/{img}"
    return img


def validate_bind_path(host_path: Path, must_exist: bool = True, allow_file: bool = False) -> Path:
    """
    Validate a host bind mount path: reject drive roots (C:\\, D:\\, /),
    null bytes, and missing paths before handing to `docker run --mount`.
    """
    raw = str(host_path)
    if not raw or "\x00" in raw:
        raise ValueError(f"非法的挂载路径: {host_path!r}")
    p = Path(host_path).resolve()
    # Reject filesystem roots such as C:\, D:\, /
    if p == p.parent:
        raise ValueError(f"安全限制：禁止直接挂载磁盘根目录: {p}")
    if must_exist and not p.exists():
        raise FileNotFoundError(f"挂载路径不存在: {p}")
    if must_exist and not allow_file and p.is_file():
        raise ValueError(f"预期为目录而非文件: {p}")
    return p


def _is_docker_installed_and_running(docker_exe: str, timeout: int = 8) -> Tuple[bool, Dict[str, Any], str]:
    cflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        proc = subprocess.run(
            [docker_exe, "info", "--format", "{{json .}}"],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=cflags,
        )
        if proc.returncode != 0:
            return False, {}, (proc.stderr or proc.stdout).strip()[:400]
        try:
            info = json.loads(proc.stdout.strip())
        except Exception:
            info = {"raw": proc.stdout.strip()[:200]}
        return True, info, ""
    except Exception as exc:
        return False, {}, str(exc)


def _image_exists_locally(docker_exe: str, image: str, timeout: int = 8) -> bool:
    cflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        proc = subprocess.run(
            [docker_exe, "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=cflags,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _probe_gpu_in_container(docker_exe: str, image: str, timeout: int = 20) -> Tuple[bool, str]:
    cflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        proc = subprocess.run(
            [
                docker_exe,
                "run",
                "--rm",
                "--gpus",
                "all",
                "--entrypoint",
                "python",
                image,
                "-c",
                "import torch; print(torch.cuda.is_available())",
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=cflags,
        )
        ok = proc.returncode == 0 and "True" in (proc.stdout or "")
        return ok, (proc.stderr or proc.stdout).strip()[:300]
    except Exception as exc:
        return False, str(exc)


def detect_docker_environment(
    app_config: Optional[Dict[str, Any]] = None,
    docker_bin: Optional[str] = None,
    probe_gpu_image: bool = False,
) -> Dict[str, Any]:
    """Detect Docker CLI, daemon status, GPU runtime, and per-engine image availability."""
    docker_exe = find_docker_binary(docker_bin)
    engine_ids = ("totalsegmentator", "cads", "monai", "custom_nnunet")
    images_status = {
        eid: {"image": resolve_engine_image(eid, app_config), "installed": False}
        for eid in engine_ids
    }

    if not docker_exe:
        return {
            "cli_installed": False,
            "daemon_running": False,
            "docker_bin": None,
            "server_version": None,
            "gpu_available": False,
            "gpu_detail": "未安装 Docker",
            "images": images_status,
            "guidance": (
                "未检测到 Docker CLI。请先安装 Docker Desktop for Windows（启用 WSL2 后端），"
                "安装并启动后即可在完全隔离的容器内运行全部 4 个分割模型，无需任何本地 Conda/Python 环境。"
            ),
        }

    running, info, err = _is_docker_installed_and_running(docker_exe)
    if not running:
        return {
            "cli_installed": True,
            "daemon_running": False,
            "docker_bin": docker_exe,
            "server_version": None,
            "gpu_available": False,
            "gpu_detail": err or "Docker Daemon 未启动",
            "images": images_status,
            "guidance": (
                "已检测到 Docker CLI，但 Docker Daemon 未运行。请打开 Docker Desktop 并等待左下角显示 Running，"
                "然后点击「重新检测」。"
            ),
        }

    first_installed_image: Optional[str] = None
    for eid in engine_ids:
        img = images_status[eid]["image"]
        exists = _image_exists_locally(docker_exe, img)
        images_status[eid]["installed"] = exists
        if exists and first_installed_image is None:
            first_installed_image = img

    runtimes = info.get("Runtimes") or {}
    has_nvidia_runtime = any("nvidia" in str(k).lower() for k in runtimes.keys())
    gpu_ok = has_nvidia_runtime
    gpu_detail = "检测到 NVIDIA 容器运行时" if has_nvidia_runtime else "未检测到 NVIDIA 容器运行时（将使用容器 CPU 模式）"

    if probe_gpu_image and first_installed_image:
        gpu_ok, probe_msg = _probe_gpu_in_container(docker_exe, first_installed_image)
        gpu_detail = "容器 GPU 实算探测通过" if gpu_ok else f"容器 GPU 不可用：{probe_msg}"

    missing_imgs = [eid for eid, st in images_status.items() if not st["installed"]]
    guidance = (
        "Docker 环境与引擎镜像已就绪。"
        if not missing_imgs
        else f"Docker 已运行，但以下引擎镜像尚未拉取/构建：{', '.join(missing_imgs)}。可在「系统设置」中一键拉取或本地构建。"
    )
    return {
        "cli_installed": True,
        "daemon_running": True,
        "docker_bin": docker_exe,
        "server_version": info.get("ServerVersion"),
        "os_type": info.get("OSType"),
        "gpu_available": gpu_ok,
        "gpu_detail": gpu_detail,
        "images": images_status,
        "guidance": guidance,
    }


def translate_payload_to_container(
    payload: Dict[str, Any],
    input_mount_host: Optional[Path],
    output_dir_host: Optional[Path],
    weights_dir_host: Path,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """
    Rewrite host Windows/POSIX paths inside a protocol-v1 worker payload into
    fixed Linux container paths (`/workspace/input/...`, `/workspace/output`, `/workspace/weights`).
    Returns `(container_payload, host_to_container_prefixes)`.
    """
    cp = dict(payload)
    cp.pop("source_dir", None)
    cp["project_root"] = "/app"
    cp["weights_dir"] = "/workspace/weights"

    prefix_map: Dict[str, str] = {"/workspace/weights": str(weights_dir_host.resolve())}

    if input_mount_host is not None and payload.get("input_path"):
        inp_host = Path(payload["input_path"]).resolve()
        if input_mount_host.is_file():
            cp["input_path"] = str(PurePosixPath("/workspace/input") / inp_host.name)
            prefix_map["/workspace/input"] = str(input_mount_host.parent.resolve())
        else:
            rel = inp_host.relative_to(input_mount_host.resolve())
            cp["input_path"] = str(PurePosixPath("/workspace/input") / PurePosixPath(*rel.parts))
            prefix_map["/workspace/input"] = str(input_mount_host.resolve())

    if output_dir_host is not None:
        cp["output_dir"] = "/workspace/output"
        prefix_map["/workspace/output"] = str(output_dir_host.resolve())

    return cp, prefix_map


def _map_container_path_to_host(cpath: Optional[str], container_to_host: Dict[str, str]) -> Optional[str]:
    if not cpath or not isinstance(cpath, str):
        return cpath
    norm = cpath.replace("\\", "/")
    for c_prefix in sorted(container_to_host.keys(), key=len, reverse=True):
        cp_norm = c_prefix.rstrip("/")
        if norm == cp_norm:
            return container_to_host[c_prefix]
        if norm.startswith(cp_norm + "/"):
            rel = norm[len(cp_norm) + 1 :]
            return str(Path(container_to_host[c_prefix]).joinpath(*rel.split("/")).resolve())
    return cpath


def translate_result_to_host(result: Dict[str, Any], container_to_host: Dict[str, str]) -> Dict[str, Any]:
    """Rewrite container output paths back to exact host filesystem paths."""
    out = dict(result)
    for k in ("primary_mask_path", "output_dir", "input_path"):
        if out.get(k):
            out[k] = _map_container_path_to_host(out[k], container_to_host)
    if out.get("mask_files"):
        out["mask_files"] = [_map_container_path_to_host(p, container_to_host) for p in out["mask_files"]]
    if isinstance(out.get("sub_masks"), dict):
        out["sub_masks"] = {k: _map_container_path_to_host(v, container_to_host) for k, v in out["sub_masks"].items()}
    return out


def validate_non_overlapping_mounts(
    weights_dir: Path,
    input_dir: Optional[Path],
    output_dir: Optional[Path],
    weights_readonly: bool = True,
) -> None:
    """Reject dangerous bind mount overlaps where writable output_dir equals or contains readonly input/weights."""
    if output_dir is None:
        return
    out_r = output_dir.resolve()
    checks = []
    if input_dir is not None:
        checks.append(("input_dir", input_dir.resolve()))
    if weights_readonly:
        checks.append(("weights_dir", weights_dir.resolve()))

    for label, ro_path in checks:
        try:
            common = os.path.commonpath([str(out_r), str(ro_path)])
        except ValueError:
            continue  # Different Windows drives cannot overlap
        if common == str(out_r):
            raise ValueError(
                f"安全限制：可写输出目录 ({out_r}) 不能与只读 {label} ({ro_path}) 相同或为其上级目录。"
            )


def build_docker_run_command(
    docker_exe: str,
    image: str,
    weights_dir: Path,
    cidfile: Path,
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    weights_readonly: bool = True,
    use_gpu: bool = True,
    shm_size: str = "4gb",
    engine_id: str = "",
    container_name: Optional[str] = None,
) -> List[str]:
    """Build a safe argv list for `docker run` using `--mount` (handles Chinese/space/cross-drive paths)."""
    weights_abs = validate_bind_path(weights_dir, must_exist=True, allow_file=False)
    in_abs = validate_bind_path(input_dir, must_exist=True, allow_file=False) if input_dir is not None else None
    out_abs = validate_bind_path(output_dir, must_exist=True, allow_file=False) if output_dir is not None else None
    validate_non_overlapping_mounts(weights_abs, in_abs, out_abs, weights_readonly=weights_readonly)

    cmd = [
        docker_exe,
        "run",
        "--rm",
        "-i",
        "--cidfile",
        str(cidfile),
    ]
    if container_name:
        cmd.extend(["--name", container_name])
    cmd.extend(
        [
            "--shm-size",
            str(shm_size),
            "--tmpfs",
            "/tmp:rw,size=2g",
        ]
    )
    if use_gpu:
        cmd.extend(["--gpus", "all"])

    w_ro = ",readonly" if weights_readonly else ""
    cmd.extend(["--mount", f"type=bind,source={weights_abs},target=/workspace/weights{w_ro}"])

    if in_abs is not None:
        cmd.extend(["--mount", f"type=bind,source={in_abs},target=/workspace/input,readonly"])

    if out_abs is not None:
        cmd.extend(["--mount", f"type=bind,source={out_abs},target=/workspace/output"])

    # Standard isolated container env vars
    cmd.extend(
        [
            "-e", "PYTHONUTF8=1",
            "-e", "PYTHONIOENCODING=utf-8",
            "-e", "nnUNet_raw=/workspace/weights",
            "-e", "nnUNet_preprocessed=/workspace/weights",
            "-e", "nnUNet_results=/workspace/weights",
        ]
    )
    if engine_id == "totalsegmentator":
        cmd.extend(["-e", "TOTALSEG_HOME_DIR=/workspace/weights", "-e", "TOTALSEG_WEIGHTS_PATH=/workspace/weights"])
    elif engine_id == "cads":
        cmd.extend(["-e", "CADS_WEIGHTS_PATH=/workspace/weights"])
    elif engine_id == "monai":
        cmd.extend(["-e", "MONAI_DATA_DIRECTORY=/workspace/weights"])

    cmd.append(image)
    return cmd


def pull_engine_image(
    engine_id: str,
    app_config: Dict[str, Any],
    progress_cb: Optional[ProgressCallback] = None,
    docker_bin: Optional[str] = None,
) -> str:
    docker_exe = find_docker_binary(docker_bin)
    if not docker_exe:
        raise RuntimeError("未检测到 Docker CLI，请先安装 Docker Desktop。")
    image = resolve_engine_image(engine_id, app_config)
    if progress_cb:
        progress_cb(5, f"正在拉取 Docker 镜像: {image} ...")
    cflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        [docker_exe, "pull", image],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=cflags,
    )
    tail: deque[str] = deque(maxlen=25)
    assert proc.stdout is not None
    for line in proc.stdout:
        s = line.strip()
        if s:
            tail.append(s)
            if progress_cb:
                progress_cb(45, s[:120])
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"拉取镜像 {image} 失败 (exit={rc}):\n" + "\n".join(tail))
    if progress_cb:
        progress_cb(100, f"镜像 {image} 拉取完成")
    return image


def build_engine_image(
    engine_id: str,
    project_root: Path,
    app_config: Dict[str, Any],
    progress_cb: Optional[ProgressCallback] = None,
    docker_bin: Optional[str] = None,
) -> str:
    docker_exe = find_docker_binary(docker_bin)
    if not docker_exe:
        raise RuntimeError("未检测到 Docker CLI，请先安装 Docker Desktop。")
    project_root = Path(project_root).resolve()
    dcfg = app_config.get("docker") or {}
    base_image = str(dcfg.get("base_image") or "medseg-hub-base:v2.1.0")
    target_image = resolve_engine_image(engine_id, app_config)
    dockerfile = ENGINE_DOCKERFILES.get(engine_id)
    if not dockerfile:
        raise ValueError(f"未知的 Docker 引擎: {engine_id}")

    cflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    def _run_build(tag: str, df_rel: str, extra_args: Optional[List[str]] = None) -> None:
        cmd = [docker_exe, "build", "-t", tag, "-f", str(project_root / df_rel)]
        if extra_args:
            cmd.extend(extra_args)
        cmd.append(str(project_root))
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=cflags,
        )
        tail: deque[str] = deque(maxlen=30)
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if s:
                tail.append(s)
                if progress_cb:
                    progress_cb(50, s[:120])
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"构建镜像 {tag} 失败 (exit={rc}):\n" + "\n".join(tail))

    if not _image_exists_locally(docker_exe, base_image):
        if progress_cb:
            progress_cb(10, f"正在构建基础镜像 {base_image} ...")
        _run_build(base_image, "docker/Dockerfile.base")

    if progress_cb:
        progress_cb(55, f"正在构建引擎镜像 {target_image} ...")
    _run_build(target_image, dockerfile, ["--build-arg", f"BASE_IMAGE={base_image}"])
    if progress_cb:
        progress_cb(100, f"镜像 {target_image} 构建完成")
    return target_image


class DockerEngineRunner:
    """Runs an engine job inside an isolated Docker container using protocol-v1 NDJSON."""

    def __init__(self, project_root: Path, app_config: Dict[str, Any], docker_bin: Optional[str] = None):
        self.project_root = Path(project_root).resolve()
        self.app_config = app_config
        self.docker_bin = docker_bin
        self._proc: Optional[subprocess.Popen] = None
        self._cidfile: Optional[Path] = None
        self._container_name: Optional[str] = None
        self._cancelled = False
        self._lock = threading.Lock()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            proc = self._proc
            cidfile = self._cidfile
            cname = self._container_name

        docker_exe = find_docker_binary(self.docker_bin)
        if docker_exe:
            targets: List[str] = []
            if cidfile and cidfile.exists():
                try:
                    cid = cidfile.read_text(encoding="utf-8").strip()
                    if cid:
                        targets.append(cid)
                except Exception:
                    pass
            if cname and cname not in targets:
                targets.append(cname)
            for t in targets:
                try:
                    subprocess.run(
                        [docker_exe, "rm", "-f", t],
                        capture_output=True,
                        timeout=10,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    )
                except Exception:
                    pass

        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _run_once(
        self,
        docker_exe: str,
        image: str,
        engine_id: str,
        container_payload: Dict[str, Any],
        container_to_host: Dict[str, str],
        weights_dir: Path,
        input_mount_dir: Optional[Path],
        output_dir: Optional[Path],
        weights_readonly: bool,
        use_gpu: bool,
        shm_size: str,
        progress_cb: Optional[ProgressCallback],
        timeout: Optional[int],
    ) -> Dict[str, Any]:
        import uuid

        tmp_dir = Path(tempfile.mkdtemp(prefix="medseg_cid_"))
        cidfile = tmp_dir / "container.cid"
        cname = f"medseg_{uuid.uuid4().hex[:12]}"
        # Docker requires --cidfile NOT to exist beforehand
        cmd = build_docker_run_command(
            docker_exe=docker_exe,
            image=image,
            weights_dir=weights_dir,
            cidfile=cidfile,
            input_dir=input_mount_dir,
            output_dir=output_dir,
            weights_readonly=weights_readonly,
            use_gpu=use_gpu,
            shm_size=shm_size,
            engine_id=engine_id,
            container_name=cname,
        )

        stderr_tail: deque[str] = deque(maxlen=40)
        result_data: Optional[Dict[str, Any]] = None
        error_info: Optional[Dict[str, Any]] = None
        cflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

        with self._lock:
            if self._cancelled:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise RuntimeError("Docker 推理任务已被用户取消")
            self._cidfile = cidfile
            self._container_name = cname
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=cflags,
            )
            proc = self._proc

        def _drain_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_tail.append(line.rstrip())

        stderr_t = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_t.start()

        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(json.dumps(container_payload, ensure_ascii=False))
            proc.stdin.close()
        except Exception:
            pass

        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    stderr_tail.append(f"[stdout] {line}")
                    continue
                etype = event.get("type")
                if etype == "progress" and progress_cb:
                    progress_cb(int(event.get("pct", 0)), str(event.get("msg", "")))
                elif etype == "result":
                    result_data = event.get("data")
                elif etype == "error":
                    error_info = event

            rc = proc.wait(timeout=timeout)
            stderr_t.join(timeout=2)
        finally:
            with self._lock:
                self._proc = None
                self._cidfile = None
                self._container_name = None
            shutil.rmtree(tmp_dir, ignore_errors=True)

        if self._cancelled:
            raise RuntimeError("Docker 推理任务已被用户取消")

        if error_info:
            raise RuntimeError(
                f"Docker 容器内引擎错误: {error_info.get('error', 'Unknown')}\n{error_info.get('traceback', '')}".strip()
            )
        if rc != 0:
            raise RuntimeError(f"Docker 容器异常退出 (exit={rc}):\n" + "\n".join(stderr_tail))
        if result_data is None:
            raise RuntimeError("Docker 容器未返回 NDJSON 结果事件。\n" + "\n".join(stderr_tail))

        return translate_result_to_host(result_data, container_to_host)

    def run_job(
        self,
        payload: Dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            self._cancelled = False

        env_info = detect_docker_environment(self.app_config, docker_bin=self.docker_bin)
        if not env_info["cli_installed"] or not env_info["daemon_running"]:
            raise RuntimeError(env_info["guidance"])

        if self._cancelled:
            raise RuntimeError("Docker 推理任务已被用户取消")

        docker_exe = env_info["docker_bin"]
        engine_id = str(payload["engine"])
        dcfg = self.app_config.get("docker") or {}
        image = resolve_engine_image(engine_id, self.app_config)
        auto_pull = bool(dcfg.get("auto_pull", True))
        use_gpu = bool(dcfg.get("use_gpu", True))
        cpu_fallback = bool(dcfg.get("cpu_fallback_in_container", True))
        shm_size = str(dcfg.get("shm_size", "4gb"))

        if not _image_exists_locally(docker_exe, image):
            if auto_pull:
                pull_engine_image(engine_id, self.app_config, progress_cb=progress_cb, docker_bin=docker_exe)
            else:
                raise RuntimeError(
                    f"未找到本地 Docker 镜像 {image}，请先在「系统设置」中拉取或构建该镜像（严禁回退到本地 Conda）。"
                )

        if self._cancelled:
            raise RuntimeError("Docker 推理任务已被用户取消")

        action = payload.get("action", "infer")
        weights_dir = Path(payload["weights_dir"]).resolve()
        weights_dir.mkdir(parents=True, exist_ok=True)
        weights_readonly = action != "download"

        input_mount_host: Optional[Path] = None
        input_mount_dir: Optional[Path] = None
        if payload.get("input_path"):
            ip = Path(payload["input_path"]).resolve()
            if ip.exists():
                input_mount_host = ip
                input_mount_dir = ip.parent if ip.is_file() else ip

        output_dir: Optional[Path] = None
        if payload.get("output_dir"):
            output_dir = Path(payload["output_dir"]).resolve()
            output_dir.mkdir(parents=True, exist_ok=True)

        p = dict(payload)
        p.setdefault("protocol_version", PROTOCOL_VERSION)
        c_payload, c_to_h = translate_payload_to_container(p, input_mount_host, output_dir, weights_dir)

        try:
            return self._run_once(
                docker_exe=docker_exe,
                image=image,
                engine_id=engine_id,
                container_payload=c_payload,
                container_to_host=c_to_h,
                weights_dir=weights_dir,
                input_mount_dir=input_mount_dir,
                output_dir=output_dir,
                weights_readonly=weights_readonly,
                use_gpu=use_gpu,
                shm_size=shm_size,
                progress_cb=progress_cb,
                timeout=timeout,
            )
        except RuntimeError as exc:
            msg = str(exc).lower()
            gpu_err = use_gpu and any(
                k in msg for k in ("could not select device driver", "nvidia", "--gpus", "cuda")
            )
            if gpu_err and cpu_fallback and not self._cancelled:
                if progress_cb:
                    progress_cb(12, "提示：容器 GPU 透传不可用，已切换为容器内 CPU 模式重试（不依赖宿主机 Conda）...")
                c_payload_cpu = dict(c_payload)
                params_cpu = dict(c_payload_cpu.get("params") or {})
                params_cpu["device"] = "cpu"
                c_payload_cpu["params"] = params_cpu
                return self._run_once(
                    docker_exe=docker_exe,
                    image=image,
                    engine_id=engine_id,
                    container_payload=c_payload_cpu,
                    container_to_host=c_to_h,
                    weights_dir=weights_dir,
                    input_mount_dir=input_mount_dir,
                    output_dir=output_dir,
                    weights_readonly=weights_readonly,
                    use_gpu=False,
                    shm_size=shm_size,
                    progress_cb=progress_cb,
                    timeout=timeout,
                )
            raise
