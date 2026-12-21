"""Portable vs. Per-User Writable Data Directory Resolution (Windows-Safe).

Ensures 3D MedSeg Hub works seamlessly whether:
1. Run from a source checkout or user-writable portable folder (e.g. D:\\3D-MedSeg-Hub or
   %LOCALAPPDATA%\\Programs\\3D-MedSeg-Hub) -> stores weights/outputs/cache/records right inside
   the chosen folder (100% portable).
2. Installed under a read-only system directory (e.g. C:\\Program Files\\3D-MedSeg-Hub) ->
   deterministically redirects ALL runtime writes (weights, outputs, cache, records, synced
   registry, user settings, logs) to %LOCALAPPDATA%\\3D-MedSeg-Hub regardless of whether the
   process is launched elevated or non-elevated.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Tuple


def _is_under_program_files(path: Path) -> bool:
    """Return True if path resides inside Windows Program Files / Program Files (x86)."""
    try:
        resolved = str(path.resolve()).lower()
    except Exception:
        resolved = str(path).lower()
    pf_roots = []
    for env_k in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
        val = (os.environ.get(env_k) or "").strip()
        if val:
            pf_roots.append(val.rstrip("\\/").lower())
    for root in pf_roots:
        if resolved == root or resolved.startswith(root + os.sep):
            return True
    return False


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".medseg_write_probe_{os.getpid()}_{uuid.uuid4().hex[:6]}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def resolve_data_root(project_root: Path) -> Path:
    """Deterministically resolve the writable user-data root for weights, cache, outputs & DB."""
    env_override = (os.environ.get("MEDSEG_DATA_DIR") or "").strip()
    if env_override:
        p = Path(env_override).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    proj = Path(project_root).resolve()

    def _local_appdata_root() -> Path:
        base = (os.environ.get("LOCALAPPDATA") or "").strip()
        root = Path(base) / "3D-MedSeg-Hub" if base else (Path.home() / ".3d_medseg_hub")
        root.mkdir(parents=True, exist_ok=True)
        return root.resolve()

    # Deterministic check: Program Files installs ALWAYS use %LOCALAPPDATA%\3D-MedSeg-Hub
    # so elevation changes (admin vs standard user) never cause downloaded weights to disappear.
    if _is_under_program_files(proj):
        return _local_appdata_root()

    # Verify both project_root and any pre-existing writable subdirectories are genuinely writable
    if not _is_dir_writable(proj):
        return _local_appdata_root()
    for sub_name in ("weights", "cache", "outputs", "records"):
        sub = proj / sub_name
        if sub.exists() and not _is_dir_writable(sub):
            return _local_appdata_root()
    return proj


def resolve_config_paths(project_root: Path, data_root: Path) -> Tuple[Path, Path]:
    """Return `(read_config_path, write_config_path)` for app_config.json."""
    bundled = Path(project_root).resolve() / "config" / "app_config.json"
    user_cfg = Path(data_root).resolve() / "config" / "app_config.json"
    if user_cfg.is_file():
        return user_cfg, user_cfg
    return bundled, user_cfg
