"""
Windows Desktop Shortcut Synchronizer for 3D MedSeg Hub.

Allows clinicians and developers to switch and sync `<Desktop>\\3D MedSeg Hub.lnk`
between:
  - standalone_exe:   3D-MedSeg-Hub\\3D_MedSeg_Hub.exe --mode docker (recommended)
  - docker_fullstack: 3D-MedSeg-Hub\\启动_3D_MedSeg_Hub.bat --docker
  - source_dev:       3D-MedSeg-Hub\\启动_3D_MedSeg_Hub.bat --source
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

LAUNCH_MODES: Dict[str, Dict[str, str]] = {
    "standalone_exe": {
        "label": "独立软件版 (.exe + Docker 容器引擎，推荐)",
        "description": "双击直接启动根目录 3D_MedSeg_Hub.exe，零本地 Python 依赖，分割引擎运行于独立 Docker 容器。",
    },
    "docker_fullstack": {
        "label": "Docker 一键启动版 (预检 Docker Desktop + 客户端)",
        "description": "启动前先检查 Docker Desktop 与镜像状态并给出中文指引，再拉起桌面客户端。",
    },
    "source_dev": {
        "label": "源码开发版 (Python 源码启动)",
        "description": "适合开发者直接调试 app/ 与 backend/ 源码。",
    },
}


def get_desktop_dir(override: Optional[Path] = None) -> Path:
    if override:
        p = Path(override).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    if os.name == "nt":
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; [Environment]::GetFolderPath('Desktop')"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        out = (proc.stdout or "").strip()
        if proc.returncode == 0 and out and Path(out).exists():
            return Path(out).resolve()
    return (Path.home() / "Desktop").resolve()


def resolve_mode_target(project_root: Path, mode: str) -> Dict[str, str]:
    project_root = Path(project_root).resolve()
    exe_path = project_root / "3D_MedSeg_Hub.exe"
    bat_path = project_root / "启动_3D_MedSeg_Hub.bat"
    for cand in ("icon_v33.ico", "icon_v32.ico", "icon.ico"):
        p = project_root / "assets" / cand
        if p.exists():
            ico_path = p
            break
    else:
        ico_path = project_root / "assets" / "icon.ico"

    if mode == "standalone_exe":
        if exe_path.exists():
            target = str(exe_path)
            args = "--mode docker"
        else:
            target = str(bat_path)
            args = "--exe"
    elif mode == "docker_fullstack":
        target = str(bat_path)
        args = "--docker"
    elif mode == "source_dev":
        target = str(bat_path)
        args = "--source"
    else:
        raise ValueError(f"Unsupported launch mode: {mode}")

    return {
        "mode": mode,
        "target": target,
        "arguments": args,
        "working_dir": str(project_root),
        "icon": f"{ico_path},0" if ico_path.exists() else "",
    }


def _ps_escape(val: str) -> str:
    return val.replace("'", "''")


def sync_desktop_shortcut(
    project_root: Path,
    mode: str = "standalone_exe",
    shortcut_name: str = "3D MedSeg Hub",
    desktop_dir: Optional[Path] = None,
    update_config: bool = True,
) -> Dict[str, Any]:
    """Create or overwrite the Windows Desktop `.lnk` shortcut for the chosen launch mode."""
    project_root = Path(project_root).resolve()
    spec = resolve_mode_target(project_root, mode)
    desk = get_desktop_dir(desktop_dir)
    lnk_path = desk / f"{shortcut_name}.lnk"

    if os.name == "nt":
        ps_script = (
            f"$ws = New-Object -ComObject WScript.Shell; "
            f"$sc = $ws.CreateShortcut('{_ps_escape(str(lnk_path))}'); "
            f"$sc.TargetPath = '{_ps_escape(spec['target'])}'; "
            f"$sc.Arguments = '{_ps_escape(spec['arguments'])}'; "
            f"$sc.WorkingDirectory = '{_ps_escape(spec['working_dir'])}'; "
            f"$sc.Description = '3D MedSeg Hub - Docker 隔离临床 3D 分割工作站 ({mode})'; "
        )
        if spec["icon"]:
            ps_script += f"$sc.IconLocation = '{_ps_escape(spec['icon'])}'; "
        ps_script += "$sc.Save();"

        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; " + ps_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"创建桌面快捷方式失败: {(proc.stderr or proc.stdout).strip()}")

    if update_config:
        cfg_path = project_root / "config" / "app_config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg.setdefault("launcher", {})
            cfg["launcher"]["selected_mode"] = mode
            cfg["launcher"]["shortcut_name"] = shortcut_name
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"shortcut_path": str(lnk_path), "exists": lnk_path.exists(), **spec}


def remove_desktop_shortcut(
    shortcut_name: str = "3D MedSeg Hub",
    desktop_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    desk = get_desktop_dir(desktop_dir)
    lnk_path = desk / f"{shortcut_name}.lnk"
    removed = False
    if lnk_path.exists():
        lnk_path.unlink()
        removed = True
    return {"shortcut_path": str(lnk_path), "removed": removed}


def read_shortcut_info(
    shortcut_name: str = "3D MedSeg Hub",
    desktop_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    desk = get_desktop_dir(desktop_dir)
    lnk_path = desk / f"{shortcut_name}.lnk"
    if not lnk_path.exists():
        return {"exists": False, "shortcut_path": str(lnk_path)}
    if os.name == "nt":
        ps = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            f"$ws = New-Object -ComObject WScript.Shell; "
            f"$sc = $ws.CreateShortcut('{_ps_escape(str(lnk_path))}'); "
            f"@{{ target=$sc.TargetPath; arguments=$sc.Arguments; working_dir=$sc.WorkingDirectory; icon=$sc.IconLocation }} | ConvertTo-Json -Compress"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if proc.returncode == 0 and (proc.stdout or "").strip():
            info = json.loads(proc.stdout.strip())
            info["exists"] = True
            info["shortcut_path"] = str(lnk_path)
            return info
    return {"exists": True, "shortcut_path": str(lnk_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync 3D MedSeg Hub Windows Desktop Shortcut")
    parser.add_argument("--mode", choices=list(LAUNCH_MODES.keys()), default="standalone_exe")
    parser.add_argument("--name", default="3D MedSeg Hub")
    parser.add_argument("--desktop-dir", default=None)
    parser.add_argument("--remove", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    ddir = Path(args.desktop_dir) if args.desktop_dir else None

    if args.status:
        print(json.dumps(read_shortcut_info(args.name, ddir), ensure_ascii=False, indent=2))
        return 0
    if args.remove:
        print(json.dumps(remove_desktop_shortcut(args.name, ddir), ensure_ascii=False, indent=2))
        return 0

    res = sync_desktop_shortcut(root, mode=args.mode, shortcut_name=args.name, desktop_dir=ddir)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
