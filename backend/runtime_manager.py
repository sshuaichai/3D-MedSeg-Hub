"""
Host hardware detection and isolated multi-engine Python runtime discovery.

Supports accurate GPU detection via `nvidia-smi` even when the GUI interpreter
uses CPU-only PyTorch, and discovers conda/venv Python runtimes across Windows,
macOS, and Linux so conflicting engines (TotalSegmentator / CADS / MONAI /
nnU-Net v2) execute cleanly in their own isolated interpreters.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil


PROBE_CODE = r"""
import importlib.util, json, sys
info = {
    "executable": sys.executable,
    "python_version": sys.version.split()[0],
    "torch_version": None,
    "cuda_available": False,
    "cuda_kernel_ok": False,
    "cuda_device": None,
    "packages": {},
}
for pkg in ("totalsegmentator", "cads", "monai", "nnunetv2", "onnxruntime", "nibabel", "SimpleITK", "torch"):
    info["packages"][pkg] = bool(importlib.util.find_spec(pkg))
if info["packages"]["torch"]:
    try:
        import torch
        info["torch_version"] = str(torch.__version__)
        has_cuda = bool(torch.cuda.is_available())
        if has_cuda:
            info["cuda_device"] = torch.cuda.get_device_name(0)
            try:
                # Verify real CUDA 3D convolution kernels exist for the active GPU arch (e.g. RTX 50-series sm_120)
                _x = torch.zeros((1, 1, 3, 3, 3), device="cuda", dtype=torch.float32)
                _w = torch.ones((1, 1, 3, 3, 3), device="cuda", dtype=torch.float32)
                _ = torch.nn.functional.conv3d(_x, _w)
                torch.cuda.synchronize()
                info["cuda_available"] = True
                info["cuda_kernel_ok"] = True
            except Exception as kexc:
                info["cuda_available"] = False
                info["cuda_kernel_ok"] = False
                info["cuda_kernel_error"] = str(kexc)[:200]
    except Exception as exc:
        info["torch_error"] = str(exc)
print(json.dumps(info))
"""

ENGINE_REQUIRED_PACKAGES: Dict[str, List[str]] = {
    "totalsegmentator": ["totalsegmentator"],
    "cads": ["cads"],
    "monai": ["monai"],
    "custom_nnunet": ["nnunetv2"],
    "ultrasound_onnx": ["onnxruntime"],
}


def detect_host_hardware() -> Dict[str, Any]:
    """Detect host CPU, RAM, and NVIDIA GPUs via nvidia-smi (falls back to torch)."""
    mem = psutil.virtual_memory()
    gpus: List[Dict[str, Any]] = []
    driver_version: Optional[str] = None
    cuda_version: Optional[str] = None

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=index,name,memory.total,memory.free,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=8,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if proc.returncode == 0:
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 5:
                        total_mib = float(parts[2])
                        free_mib = float(parts[3])
                        gpus.append(
                            {
                                "index": int(parts[0]),
                                "name": parts[1],
                                "total_vram_gb": round(total_mib / 1024.0, 1),
                                "free_vram_gb": round(free_mib / 1024.0, 1),
                                "driver_version": parts[4],
                            }
                        )
                        driver_version = parts[4]
        except Exception:
            pass

        try:
            hdr = subprocess.run(
                [nvidia_smi],
                capture_output=True,
                text=True,
                timeout=6,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if hdr.returncode == 0 and "CUDA Version:" in hdr.stdout:
                frag = hdr.stdout.split("CUDA Version:", 1)[1].strip()
                cuda_version = frag.split()[0]
        except Exception:
            pass

    if not gpus:
        try:
            import torch

            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    gpus.append(
                        {
                            "index": i,
                            "name": props.name,
                            "total_vram_gb": round(props.total_memory / (1024**3), 1),
                            "free_vram_gb": None,
                            "driver_version": None,
                        }
                    )
        except Exception:
            pass

    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu_cores": psutil.cpu_count(logical=True) or 1,
        "cpu_physical": psutil.cpu_count(logical=False) or 1,
        "ram_total_gb": round(mem.total / (1024**3), 1),
        "ram_available_gb": round(mem.available / (1024**3), 1),
        "cuda_available": bool(gpus),
        "cuda_version": cuda_version,
        "driver_version": driver_version,
        "gpus": gpus,
    }


def _is_valid_python_interpreter(p: Path) -> bool:
    """Reject frozen PyInstaller GUI executables (e.g. 3D_MedSeg_Hub.exe) to prevent self-spawn loops."""
    name_l = p.name.lower()
    if getattr(sys, "frozen", False):
        try:
            if p.resolve() == Path(sys.executable).resolve():
                return False
        except Exception:
            pass
    if os.name == "nt":
        return name_l in ("python.exe", "python3.exe", "pythonw.exe") or (
            name_l.startswith("python3.") and name_l.endswith(".exe")
        )
    return name_l == "python" or name_l.startswith("python3")


def _candidate_python_paths(app_config: Optional[Dict[str, Any]] = None) -> List[Path]:
    candidates: List[Path] = []
    seen = set()

    def _add(p: Path) -> None:
        try:
            rp = p.resolve()
        except Exception:
            rp = p
        key = str(rp).lower() if os.name == "nt" else str(rp)
        if key not in seen and p.exists() and p.is_file() and _is_valid_python_interpreter(rp):
            seen.add(key)
            candidates.append(rp)

    if not getattr(sys, "frozen", False):
        _add(Path(sys.executable))

    if app_config:
        for val in (app_config.get("engine_runtimes") or {}).values():
            if val and str(val).lower() != "auto":
                _add(Path(str(val)))

    exe_name = "python.exe" if os.name == "nt" else "python"
    home = Path.home()

    env_roots: List[Path] = [
        home / ".conda" / "envs",
        home / "anaconda3" / "envs",
        home / "miniconda3" / "envs",
        home / "miniforge3" / "envs",
        home / "mambaforge" / "envs",
    ]
    if os.name == "nt":
        for drive in ("C:", "D:", "E:"):
            for base in ("Anaconda", "Anaconda3", "Miniconda", "Miniconda3", "Miniforge3", "anaconda3", "miniconda3"):
                env_roots.append(Path(f"{drive}/{base}/envs"))
        env_roots.append(home / "AppData" / "Local" / "anaconda3" / "envs")
        env_roots.append(home / "AppData" / "Local" / "miniconda3" / "envs")
    else:
        env_roots.extend([Path("/opt/conda/envs"), Path("/opt/anaconda3/envs"), Path("/opt/miniconda3/envs")])

    for root in env_roots:
        if root.exists() and root.is_dir():
            for child in sorted(root.iterdir()):
                if child.is_dir():
                    py = child / exe_name if os.name == "nt" else child / "bin" / exe_name
                    _add(py)

    # Check local project .venv
    project_root = Path(__file__).resolve().parent.parent
    for venv_name in (".venv", "venv"):
        py = (
            project_root / venv_name / "Scripts" / exe_name
            if os.name == "nt"
            else project_root / venv_name / "bin" / exe_name
        )
        _add(py)

    return candidates


def probe_python_runtime(python_exe: Path, timeout: int = 25) -> Dict[str, Any]:
    """Probe a single Python interpreter for PyTorch, CUDA, and supported engines."""
    if not _is_valid_python_interpreter(Path(python_exe)):
        return {
            "executable": str(python_exe),
            "ok": False,
            "error": "Skipped non-Python / frozen GUI executable",
            "packages": {},
            "cuda_available": False,
            "env_name": _infer_env_name(Path(python_exe)),
        }
    try:
        proc = subprocess.run(
            [str(python_exe), "-c", PROBE_CODE],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if proc.returncode != 0:
            return {
                "executable": str(python_exe),
                "ok": False,
                "error": (proc.stderr or proc.stdout).strip()[:300],
                "packages": {},
                "cuda_available": False,
            }
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        data["ok"] = True
        data["env_name"] = _infer_env_name(Path(data["executable"]))
        return data
    except Exception as exc:
        return {
            "executable": str(python_exe),
            "ok": False,
            "error": str(exc),
            "packages": {},
            "cuda_available": False,
            "env_name": _infer_env_name(python_exe),
        }


def _infer_env_name(py_path: Path) -> str:
    parts = py_path.parts
    for i, part in enumerate(parts):
        if part.lower() == "envs" and i + 1 < len(parts):
            return parts[i + 1]
    if ".venv" in [p.lower() for p in parts]:
        return ".venv"
    return py_path.parent.name or "system"


def discover_python_runtimes(
    app_config: Optional[Dict[str, Any]] = None,
    cache_path: Optional[Path] = None,
    force_refresh: bool = False,
    ttl_seconds: int = 3600,
) -> List[Dict[str, Any]]:
    """Discover and probe candidate Python runtimes, caching results to disk."""
    if cache_path and not force_refresh and cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if time.time() - float(cached.get("timestamp", 0)) < ttl_seconds:
                runtimes = [r for r in cached.get("runtimes", []) if Path(r.get("executable", "")).exists()]
                if runtimes:
                    return runtimes
        except Exception:
            pass

    candidates = _candidate_python_paths(app_config)
    results: List[Dict[str, Any]] = []
    for py in candidates:
        res = probe_python_runtime(py)
        # Keep interpreters that either succeeded with at least one relevant package or match current sys.executable
        pkgs = res.get("packages") or {}
        if (
            res.get("ok")
            and (
                any(pkgs.get(k) for k in ("totalsegmentator", "cads", "monai", "nnunetv2", "onnxruntime"))
                or Path(res["executable"]).resolve() == Path(sys.executable).resolve()
            )
        ):
            results.append(res)

    if cache_path:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({"timestamp": time.time(), "runtimes": results}, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    return results


def resolve_engine_python(
    engine_id: str,
    app_config: Optional[Dict[str, Any]] = None,
    runtimes: Optional[List[Dict[str, Any]]] = None,
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Resolve the best Python interpreter for an engine (override > CUDA match > CPU match > current)."""
    overrides = (app_config or {}).get("engine_runtimes") or {}
    override = overrides.get(engine_id, "auto")
    if override and str(override).lower() != "auto":
        ov_path = Path(str(override))
        if ov_path.exists():
            return {
                "executable": str(ov_path.resolve()),
                "source": "override",
                "env_name": _infer_env_name(ov_path),
                "cuda_available": None,
            }

    if runtimes is None:
        runtimes = discover_python_runtimes(app_config=app_config, cache_path=cache_path)

    required = ENGINE_REQUIRED_PACKAGES.get(engine_id, [])
    matching = [
        r
        for r in runtimes
        if r.get("ok") and all((r.get("packages") or {}).get(p, False) for p in required)
    ]

    if matching:
        # Prefer CUDA-enabled runtimes, dedicated env matches (nnuv2 for nnUNet/MONAI), and newer torch
        def _score(r: Dict[str, Any]) -> tuple:
            name_l = r.get("env_name", "").lower()
            is_cuda = 1 if r.get("cuda_available") else 0
            if engine_id == "custom_nnunet":
                # Prefer general nnU-Net environments over single-purpose CADS/TS envs
                if name_l in ("nnuv2", "nnunet", "nnunetv2", "nnint"):
                    env_pref = 2
                elif name_l in ("cads", "totalsegmentator"):
                    env_pref = 0
                else:
                    env_pref = 1
            elif engine_id == "monai":
                env_pref = 2 if ("monai" in name_l or name_l == "nnuv2") else 1
            else:
                env_pref = 2 if engine_id in name_l else 1
            tv = str(r.get("torch_version") or "0.0")
            try:
                t_parts = tuple(int(x) for x in tv.split("+", 1)[0].split(".")[:2])
            except Exception:
                t_parts = (0, 0)
            return (is_cuda, env_pref, t_parts, len(r.get("packages") or {}))

        matching.sort(key=_score, reverse=True)
        best = matching[0]
        return {
            "executable": best["executable"],
            "source": "auto-discovered",
            "env_name": best.get("env_name", "unknown"),
            "cuda_available": bool(best.get("cuda_available")),
            "torch_version": best.get("torch_version"),
        }

    return {
        "executable": sys.executable,
        "source": "fallback-current",
        "env_name": _infer_env_name(Path(sys.executable)),
        "cuda_available": False,
        "warning": f"未在已扫描环境中检测到 {engine_id} 依赖包 {required}",
    }


def _main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    cfg_path = project_root / "config" / "app_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    cache_path = project_root / "cache" / "runtime_probe.json"

    hw = detect_host_hardware()
    rts = discover_python_runtimes(app_config=cfg, cache_path=cache_path, force_refresh=True)
    resolved = {
        eid: resolve_engine_python(eid, app_config=cfg, runtimes=rts)
        for eid in ("totalsegmentator", "cads", "monai", "custom_nnunet")
    }
    print(json.dumps({"hardware": hw, "runtimes": rts, "resolved_engines": resolved}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
