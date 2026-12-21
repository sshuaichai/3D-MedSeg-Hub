"""
Versioned NDJSON subprocess worker & runner for isolated multi-engine execution.

Protocol v1:
- Parent writes one JSON job payload to child stdin and closes stdin.
- Child redirects arbitrary library print() noise to stderr and writes strict
  line-delimited JSON (NDJSON) events to stdout:
    {"type": "progress", "pct": int, "msg": str}
    {"type": "result",   "data": {...}}
    {"type": "error",    "error": str, "traceback": str}
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
import traceback
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from engines.base import InferenceResult, ProgressCallback

PROTOCOL_VERSION = 1


def _build_engine(engine_id: str, weights_dir: Path, source_dir: Optional[Path] = None, project_root: Optional[Path] = None):
    from engines import CADSEngine, GenericNNUNetEngine, MONAIEngine, TotalSegmentatorEngine, UltrasoundONNXEngine

    if engine_id == "totalsegmentator":
        return TotalSegmentatorEngine(weights_dir=weights_dir, source_dir=source_dir, project_root=project_root)
    if engine_id == "cads":
        return CADSEngine(weights_dir=weights_dir, source_dir=source_dir, project_root=project_root)
    if engine_id == "monai":
        return MONAIEngine(weights_dir=weights_dir, source_dir=source_dir, project_root=project_root)
    if engine_id == "custom_nnunet":
        return GenericNNUNetEngine(weights_dir=weights_dir, source_dir=source_dir, project_root=project_root)
    if engine_id == "ultrasound_onnx":
        return UltrasoundONNXEngine(weights_dir=weights_dir, source_dir=source_dir, project_root=project_root)
    raise ValueError(f"Unknown engine_id: {engine_id}")


def _emit(proto_out, event: Dict[str, Any]) -> None:
    proto_out.write(json.dumps(event, ensure_ascii=False) + "\n")
    proto_out.flush()


def worker_main() -> int:
    """Child process entrypoint: python -m backend.worker_runner"""
    proto_out = sys.__stdout__
    raw = sys.stdin.read()
    if not raw.strip():
        _emit(proto_out, {"type": "error", "error": "Empty worker payload on stdin", "traceback": ""})
        return 2

    try:
        payload = json.loads(raw)
        if int(payload.get("protocol_version", 1)) != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported protocol_version: {payload.get('protocol_version')}")

        # Ensure backend directory is importable regardless of cwd
        project_root = Path(payload.get("project_root") or Path(__file__).resolve().parent.parent).resolve()
        backend_dir = str(project_root / "backend")
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)

        action = payload.get("action", "infer")
        engine_id = payload["engine"]
        weights_dir = Path(payload["weights_dir"]).resolve()
        source_dir = Path(payload["source_dir"]).resolve() if payload.get("source_dir") else None

        def _progress(pct: int, msg: str) -> None:
            _emit(proto_out, {"type": "progress", "pct": int(pct), "msg": str(msg)})

        # Redirect library stdout noise to stderr so NDJSON stays pure
        with contextlib.redirect_stdout(sys.stderr):
            if action == "probe":
                eng = _build_engine(engine_id, weights_dir, source_dir, project_root)
                _emit(proto_out, {"type": "result", "data": eng.is_available()})
                return 0

            if action == "mock_infer":
                # Used for offline automated testing of NDJSON protocol & cancellation
                import time

                delay = float((payload.get("params") or {}).get("delay_sec", 0.05))
                steps = int((payload.get("params") or {}).get("steps", 3))
                for i in range(1, steps + 1):
                    _progress(int(i * 90 / steps), f"mock step {i}/{steps}")
                    time.sleep(delay)
                _emit(
                    proto_out,
                    {
                        "type": "result",
                        "data": {
                            "engine": engine_id,
                            "task": payload.get("task", "mock"),
                            "input_path": str(payload.get("input_path", "")),
                            "output_dir": str(payload.get("output_dir", "")),
                            "primary_mask_path": payload.get("params", {}).get("mock_mask_path"),
                            "mask_files": [],
                            "sub_masks": {},
                            "label_map": {},
                            "warnings": [],
                            "metadata": {"mock": True},
                        },
                    },
                )
                return 0

            eng = _build_engine(engine_id, weights_dir, source_dir, project_root)
            if action == "infer":
                res = eng.run_inference(
                    input_path=Path(payload["input_path"]),
                    output_dir=Path(payload["output_dir"]),
                    task=str(payload.get("task", "total")),
                    params=payload.get("params") or {},
                    progress_cb=_progress,
                )
                _emit(
                    proto_out,
                    {
                        "type": "result",
                        "data": {
                            "engine": res.engine,
                            "task": res.task,
                            "input_path": res.input_path,
                            "output_dir": res.output_dir,
                            "primary_mask_path": res.primary_mask_path,
                            "mask_files": res.mask_files,
                            "sub_masks": res.sub_masks,
                            "label_map": {str(k): v for k, v in (res.label_map or {}).items()},
                            "warnings": res.warnings,
                            "metadata": res.metadata,
                        },
                    },
                )
                return 0

            if action == "download":
                model_entry = payload["model_entry"]
                mirror_prefix = str(payload.get("mirror_prefix", ""))
                if engine_id == "cads":
                    out_dir = eng.download_model(model_entry, progress_cb=_progress, mirror_prefix=mirror_prefix)
                elif engine_id == "monai":
                    out_dir = eng.download_model(model_entry, progress_cb=_progress, mirror_prefix=mirror_prefix)
                else:
                    out_dir = eng.download_model(model_entry, progress_cb=_progress)
                _emit(proto_out, {"type": "result", "data": {"output_dir": str(out_dir)}})
                return 0

            raise ValueError(f"Unsupported action: {action}")

    except Exception as exc:
        _emit(
            proto_out,
            {
                "type": "error",
                "error": str(exc),
                "traceback": traceback.format_exc()[-2000:],
            },
        )
        return 1


class SubprocessEngineRunner:
    """Runs an engine job in an isolated Python subprocess with NDJSON streaming & cancellation."""

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root).resolve()
        self._proc: Optional[subprocess.Popen] = None
        self._cancelled = False
        self._lock = threading.Lock()

    def cancel(self) -> None:
        """Terminate the running subprocess tree cleanly."""
        with self._lock:
            self._cancelled = True
            proc = self._proc
        if proc and proc.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        capture_output=True,
                        timeout=8,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                else:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def run_job(
        self,
        python_executable: str,
        payload: Dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
        extra_env: Optional[Dict[str, str]] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute a protocol-v1 worker payload and return the result dict."""
        payload = dict(payload)
        payload.setdefault("protocol_version", PROTOCOL_VERSION)
        payload.setdefault("project_root", str(self.project_root))

        # Only fall back to in-process inside a PyInstaller bundle when NO external Python interpreter is resolved
        is_self_exe = False
        try:
            is_self_exe = Path(python_executable).resolve() == Path(sys.executable).resolve()
        except Exception:
            pass
        if getattr(sys, "frozen", False) and is_self_exe and payload.get("action") == "infer":
            eng = _build_engine(
                payload["engine"],
                Path(payload["weights_dir"]),
                Path(payload["source_dir"]) if payload.get("source_dir") else None,
                self.project_root,
            )
            res = eng.run_inference(
                input_path=Path(payload["input_path"]),
                output_dir=Path(payload["output_dir"]),
                task=str(payload.get("task", "total")),
                params=payload.get("params") or {},
                progress_cb=progress_cb,
            )
            return {
                "engine": res.engine,
                "task": res.task,
                "input_path": res.input_path,
                "output_dir": res.output_dir,
                "primary_mask_path": res.primary_mask_path,
                "mask_files": res.mask_files,
                "sub_masks": res.sub_masks,
                "label_map": {str(k): v for k, v in (res.label_map or {}).items()},
                "warnings": res.warnings,
                "metadata": res.metadata,
            }

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        if extra_env:
            env.update(extra_env)

        # Ensure isolated weight directory env vars are always injected
        wdir = str(Path(payload["weights_dir"]).resolve())
        eng_id = payload.get("engine")
        if eng_id == "totalsegmentator":
            env["TOTALSEG_HOME_DIR"] = wdir
            env["TOTALSEG_WEIGHTS_PATH"] = wdir
            env["nnUNet_raw"] = wdir
            env["nnUNet_preprocessed"] = wdir
            env["nnUNet_results"] = wdir
        elif eng_id == "cads":
            env["CADS_WEIGHTS_PATH"] = wdir
            env["nnUNet_raw"] = wdir
            env["nnUNet_preprocessed"] = wdir
            env["nnUNet_results"] = wdir
        elif eng_id == "monai":
            env["MONAI_DATA_DIRECTORY"] = wdir
        elif eng_id == "custom_nnunet":
            env["nnUNet_raw"] = wdir
            env["nnUNet_preprocessed"] = wdir
            env["nnUNet_results"] = wdir

        worker_script = str(self.project_root / "backend" / "worker_runner.py")
        cmd = [str(python_executable), worker_script]

        stderr_tail: deque[str] = deque(maxlen=40)
        result_data: Optional[Dict[str, Any]] = None
        error_info: Optional[Dict[str, Any]] = None

        with self._lock:
            self._cancelled = False
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(self.project_root),
                env=env,
                bufsize=1,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            proc = self._proc

        def _drain_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_tail.append(line.rstrip())

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(json.dumps(payload, ensure_ascii=False))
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
            stderr_thread.join(timeout=2)
        finally:
            with self._lock:
                self._proc = None

        if self._cancelled:
            raise RuntimeError("任务已被用户取消")

        if error_info:
            detail = error_info.get("error", "Unknown worker error")
            tb = error_info.get("traceback", "")
            raise RuntimeError(f"引擎子进程错误: {detail}\n{tb}".strip())

        if rc != 0:
            tail = "\n".join(stderr_tail)
            raise RuntimeError(f"引擎子进程异常退出 (exit={rc}):\n{tail}".strip())

        if result_data is None:
            tail = "\n".join(stderr_tail)
            raise RuntimeError(f"引擎子进程未返回结果事件。\n{tail}".strip())

        return result_data


class FatalRuntimeError(RuntimeError):
    """Non-recoverable execution environment error (e.g., Docker stopped + no local engine)."""


def _can_use_local_runtime(
    project_root: Path,
    app_config: Dict[str, Any],
    engine_id: str,
) -> tuple[bool, Dict[str, Any]]:
    from runtime_manager import resolve_engine_python

    py_info = resolve_engine_python(
        engine_id,
        app_config=app_config,
        cache_path=Path(project_root) / "cache" / "runtime_probe.json",
    )
    ok = bool(py_info.get("executable")) and not py_info.get("warning")
    return ok, py_info


def preflight_engine_runtime(
    project_root: Path,
    app_config: Dict[str, Any],
    engine_id: str,
) -> tuple[str, str]:
    """
    Fast pre-flight check before launching single or batch inference.
    Returns `(resolved_mode, detail_label)` or raises `FatalRuntimeError` immediately.
    """
    mode = str(app_config.get("execution_mode", "docker")).lower()
    if mode in ("docker", "docker_strict"):
        from docker_runner import _is_docker_installed_and_running, find_docker_binary, resolve_engine_image

        docker_exe = find_docker_binary()
        if docker_exe:
            running, _info, _err = _is_docker_installed_and_running(docker_exe, timeout=4)
            if running:
                return "docker", f"docker:{resolve_engine_image(engine_id, app_config)}"

        fallback_allowed = mode != "docker_strict" and bool(
            (app_config.get("docker") or {}).get("fallback_to_local_gpu", True)
        )
        if fallback_allowed:
            local_ok, py_info = _can_use_local_runtime(project_root, app_config, engine_id)
            if local_ok:
                return "local_fallback", f"local-fallback:{py_info.get('env_name', py_info['executable'])}"
            raise FatalRuntimeError(
                f"Docker Desktop 未运行，且本机未检测到支持 {engine_id} 的 Python 引擎环境"
                f"（{py_info.get('warning', '请启动 Docker Desktop 或安装对应引擎依赖')}）。"
            )
        raise FatalRuntimeError(
            "Docker Desktop 未安装或未启动，且已关闭本地 GPU 自动回退。请先启动 Docker Desktop，或在「系统设置」中切换为本地 Python 子进程模式。"
        )

    local_ok, py_info = _can_use_local_runtime(project_root, app_config, engine_id)
    if not local_ok:
        raise FatalRuntimeError(
            f"本地子进程模式下未检测到支持 {engine_id} 的 Python 环境：{py_info.get('warning', '')}"
        )
    return "local_subprocess", f"local:{py_info.get('env_name', py_info['executable'])}"


def execute_engine_job(
    project_root: Path,
    app_config: Dict[str, Any],
    engine_id: str,
    payload: Dict[str, Any],
    progress_cb: Optional[ProgressCallback] = None,
    on_runner_created: Optional[Callable[[Any], None]] = None,
    timeout: Optional[int] = None,
) -> tuple[Dict[str, Any], str]:
    """
    Unified execution dispatcher honoring `app_config["execution_mode"]`:
      - "docker" (default): uses isolated Docker container when Docker Daemon is running;
        when Docker is unavailable and `docker.fallback_to_local_gpu` is enabled (default True),
        transparently falls back to a verified local GPU/Python engine environment.
      - "docker_strict": strictly requires Docker (never falls back to host Python).
      - "local_subprocess": runs directly in discovered local Python subprocess.
    Returns `(result_dict, execution_label)`.
    """
    resolved_mode, resolved_label = preflight_engine_runtime(project_root, app_config, engine_id)
    if resolved_mode == "docker":
        from docker_runner import DockerEngineRunner

        runner = DockerEngineRunner(project_root=project_root, app_config=app_config)
        if on_runner_created:
            on_runner_created(runner)
        res = runner.run_job(payload=payload, progress_cb=progress_cb, timeout=timeout)
        return res, resolved_label

    _, py_info = _can_use_local_runtime(project_root, app_config, engine_id)
    if resolved_mode == "local_fallback" and progress_cb:
        dev_tag = "GPU" if py_info.get("cuda_available") else "CPU"
        progress_cb(3, f"Docker 未启动，已自动切换至本机 {dev_tag} 环境 ({py_info.get('env_name', 'local')}) 推理...")

    runner = SubprocessEngineRunner(project_root)
    if on_runner_created:
        on_runner_created(runner)
    res = runner.run_job(
        python_executable=py_info["executable"],
        payload=payload,
        progress_cb=progress_cb,
        timeout=timeout,
    )
    return res, resolved_label


def result_dict_to_inference_result(data: Dict[str, Any]) -> InferenceResult:
    raw_lmap = data.get("label_map") or {}
    label_map = {int(k): v for k, v in raw_lmap.items()}
    return InferenceResult(
        engine=str(data.get("engine", "")),
        task=str(data.get("task", "")),
        input_path=str(data.get("input_path", "")),
        output_dir=str(data.get("output_dir", "")),
        primary_mask_path=data.get("primary_mask_path"),
        mask_files=list(data.get("mask_files") or []),
        sub_masks=dict(data.get("sub_masks") or {}),
        label_map=label_map,
        warnings=list(data.get("warnings") or []),
        metadata=dict(data.get("metadata") or {}),
    )


if __name__ == "__main__":
    # Ensure sibling backend imports work when invoked as script directly
    _backend_dir = str(Path(__file__).resolve().parent)
    if _backend_dir not in sys.path:
        sys.path.insert(0, _backend_dir)
    sys.exit(worker_main())
