"""
Package 3D MedSeg Hub v3.0 into a standalone Windows desktop executable (.exe)
bundling the Codex/Astra modern web frontend (QWebEngineView), Blender 3D icon
& hero assets, registry/subprojects/docker configs, and QtWebEngine runtime while
excluding heavy ML packages (torch/monai/vtk/pyvista).

Usage:
  python scripts/build_exe.py --check
  python scripts/build_exe.py --install-root
  python scripts/build_exe.py --install-root --zip
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ensure_icon() -> Path:
    ico = PROJECT_ROOT / "assets" / "icon_v33.ico"
    if ico.exists():
        return ico
    ico_fallback = PROJECT_ROOT / "assets" / "icon.ico"
    from make_icon import generate_ico

    generate_ico(PROJECT_ROOT / "assets" / "icon.svg", ico_fallback)
    return ico_fallback


def build_command(ico_path: Path) -> list[str]:
    sep = ";" if sys.platform.startswith("win") else ":"
    excludes = [
        "torch", "torchvision", "torchaudio", "monai", "nnunetv2",
        "totalsegmentator", "cads", "onnxruntime", "tensorflow",
        "pytest", "py", "IPython",
        "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.Qt3DCore",
        "PySide6.Qt3DRender", "PySide6.QtQuick", "PySide6.QtQml",
    ]
    exclude_args: list[str] = []
    for ex in excludes:
        exclude_args.extend(["--exclude-module", ex])

    return [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onedir",
        "--windowed",
        "--name",
        "3D_MedSeg_Hub",
        "--icon",
        str(ico_path),
        *exclude_args,
        "--collect-all",
        "PySide6.QtWebEngineCore",
        "--collect-binaries",
        "vtkmodules",
        "--hidden-import", "vtk",
        "--hidden-import", "vtkmodules",
        "--hidden-import", "vtkmodules.all",
        "--hidden-import", "vtkmodules.util.numpy_support",
        "--hidden-import", "pyvista",
        "--collect-submodules", "pyvista",
        "--add-data",
        f"{PROJECT_ROOT / 'backend' / 'worker_runner.py'}{sep}backend",
        "--add-data",
        f"{PROJECT_ROOT / 'backend' / 'engines' / '_nnunet_cli_entry.py'}{sep}backend/engines",
        "--add-data",
        f"{PROJECT_ROOT / 'backend' / 'engines' / 'nnunet_ext_trainers'}{sep}backend/engines/nnunet_ext_trainers",
        "--add-data",
        f"{PROJECT_ROOT / 'scripts' / 'sync_shortcut.py'}{sep}scripts",
        "--hidden-import", "app_paths",
        "--hidden-import", "local_server",
        "--hidden-import", "web_window",
        "--hidden-import", "privacy_export",
        "--hidden-import", "label_composer",
        "--hidden-import", "batch_io",
        "--hidden-import", "windowing",
        "--hidden-import", "download_utils",
        "--hidden-import", "label_registry",
        "--hidden-import", "engines.ultrasound_onnx_engine",
        "--hidden-import", "vtk_renderer",
        "--hidden-import", "docker_runner",
        "--hidden-import", "runtime_manager",
        "--hidden-import", "worker_runner",
        "--hidden-import", "image_io",
        "--hidden-import", "mesh_export",
        "--hidden-import", "report_generator",
        "--hidden-import", "case_store",
        "--hidden-import", "batch_runner",
        "--hidden-import", "app_updater",
        "--hidden-import", "sync_shortcut",
        "--hidden-import", "shortcut_dialog",
        "--hidden-import", "PySide6.QtWebEngineWidgets",
        "--hidden-import", "PySide6.QtWebChannel",
        "--hidden-import", "PySide6.QtNetwork",
        "--paths", str(PROJECT_ROOT / "app"),
        "--paths", str(PROJECT_ROOT / "backend"),
        "--paths", str(PROJECT_ROOT / "scripts"),
        str(PROJECT_ROOT / "app" / "run_desktop.py"),
    ]


def copy_runtime_sidecars(target_dir: Path) -> None:
    """Copy clean, deduplicated runtime assets into dist/3D_MedSeg_Hub (excluding private/local cache)."""
    for folder in ("frontend", "config", "registry", "subprojects", "docker"):
        src = PROJECT_ROOT / folder
        dst = target_dir / folder
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)
    # Copy assets ONCE at top level while excluding any local private DICOM labels
    assets_src = PROJECT_ROOT / "assets"
    if assets_src.exists():
        shutil.copytree(
            assets_src,
            target_dir / "assets",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("dicom_labels", "*.tmp", "Thumbs.db", ".DS_Store"),
        )
    # Copy lightweight demo manifests (~0.3 MB) without legacy multi-hundred-MB scratch outputs
    sc_src = PROJECT_ROOT / "sample_cases"
    if sc_src.exists():
        sc_dst = target_dir / "sample_cases"
        sc_dst.mkdir(parents=True, exist_ok=True)
        for mf in sc_src.glob("demo_*manifest.json"):
            shutil.copy2(mf, sc_dst / mf.name)
    for fname in ("docker-compose.yml", "启动_3D_MedSeg_Hub.bat", "同步桌面快捷方式.bat", "README.md", "LICENSE", "WEIGHTS_LICENSES.md"):
        src = PROJECT_ROOT / fname
        if src.exists():
            shutil.copy2(src, target_dir / fname)


def install_to_root(dist_dir: Path) -> None:
    exe_src = dist_dir / "3D_MedSeg_Hub.exe"
    int_src = dist_dir / "_internal"
    exe_dst = PROJECT_ROOT / "3D_MedSeg_Hub.exe"
    int_dst = PROJECT_ROOT / "_internal"
    if not exe_src.exists():
        raise FileNotFoundError(f"Built executable not found: {exe_src}")
    if int_dst.exists():
        shutil.rmtree(int_dst)
    shutil.copy2(exe_src, exe_dst)
    if int_src.exists():
        shutil.copytree(int_src, int_dst)
    print(f"已安装根目录一键启动版本: {exe_dst}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build standalone 3D MedSeg Hub v3.0 executable")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--install-root", action="store_true")
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    required = [
        PROJECT_ROOT / "assets" / "icon.png",
        PROJECT_ROOT / "frontend" / "index.html",
        PROJECT_ROOT / "frontend" / "assets" / "hero_3d.png",
        PROJECT_ROOT / "config" / "app_config.json",
        PROJECT_ROOT / "registry" / "models.json",
        PROJECT_ROOT / "subprojects",
        PROJECT_ROOT / "docker",
        PROJECT_ROOT / "docker-compose.yml",
        PROJECT_ROOT / "app" / "run_desktop.py",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print("Missing required packaging inputs:", missing, file=sys.stderr)
        return 1

    ico_path = ensure_icon() if not args.check else (PROJECT_ROOT / "assets" / "icon.ico")
    cmd = build_command(ico_path)
    if args.check:
        print("PyInstaller check OK. Command:")
        print(" ".join(cmd))
        return 0

    print("开始打包 3D MedSeg Hub v3.0 (Astra WebEngine + Blender 3D Icon) ...")
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
    dist_dir = PROJECT_ROOT / "dist" / "3D_MedSeg_Hub"
    copy_runtime_sidecars(dist_dir)
    print(f"打包完成！位于: {dist_dir}")

    if args.install_root:
        install_to_root(dist_dir)

    if args.zip and dist_dir.exists():
        zip_path = PROJECT_ROOT / "dist" / "3D_MedSeg_Hub_win64.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in dist_dir.rglob("*"):
                if fp.is_file():
                    zf.write(fp, arcname=fp.relative_to(dist_dir))
        print(f"Release ZIP 已生成: {zip_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
