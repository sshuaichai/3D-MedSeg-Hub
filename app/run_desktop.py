"""
3D MedSeg Hub v3.0 — 原生独立桌面软件启动入口。
默认启动 Codex/Astra 设计的现代玻璃感 QWebEngineView 工作站；
支持 --legacy-qt 回退经典 Qt 界面，--smoke-test 做自动化端到端冒烟验证。
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path


def _resolve_project_root() -> Path:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "config" / "app_config.json").exists():
            return exe_dir
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass and (Path(meipass) / "config" / "app_config.json").exists():
            return Path(meipass).resolve()
        return exe_dir
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = _resolve_project_root()
APP_DIR = Path(__file__).resolve().parent
for p in (str(APP_DIR), str(PROJECT_ROOT / "backend"), str(PROJECT_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
if getattr(sys, "frozen", False):
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        for sub in ("", "app", "backend", "scripts"):
            sp = str(Path(meipass) / sub) if sub else str(meipass)
            if sp not in sys.path:
                sys.path.insert(0, sp)


def main() -> int:
    parser = argparse.ArgumentParser(description="3D MedSeg Hub v3.0 Desktop Client")
    parser.add_argument("--mode", choices=["docker", "local_subprocess"], default=None)
    parser.add_argument("--legacy-qt", action="store_true", help="Launch legacy pure Qt widget UI")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--sync-shortcut", choices=["standalone_exe", "docker_fullstack", "source_dev"], default=None)
    args, qt_args = parser.parse_known_args()

    if args.sync_shortcut:
        from sync_shortcut import sync_desktop_shortcut

        res = sync_desktop_shortcut(PROJECT_ROOT, mode=args.sync_shortcut)
        print(res)
        return 0

    if args.smoke_test:
        # 1. Verify embedded local server + Astra frontend assets + bootstrap API cleanly
        from local_server import LocalWorkstationServer

        srv = LocalWorkstationServer(PROJECT_ROOT, mode_override=args.mode)
        url = srv.start()
        try:
            with urllib.request.urlopen(url + "api/bootstrap", timeout=10) as r:
                data = json.loads(r.read().decode("utf-8"))
            assert len(data["models"]) >= 25, f"Expected >=25 models, got {len(data['models'])}"
            for asset in ("index.html", "css/tokens.css", "css/app.css", "js/app.js", "assets/icon.png", "assets/hero_3d.png"):
                with urllib.request.urlopen(url + asset, timeout=10) as r:
                    assert r.status == 200, f"Asset {asset} failed: {r.status}"
            vtk_ok = srv.state.vtk_renderer.is_available()
            print(
                f"SMOKE_TEST_OK root={PROJECT_ROOT} mode={data['config'].get('execution_mode')} "
                f"models={len(data['models'])} demo_ready={bool(data.get('demo'))} vtk_3d={vtk_ok}"
            )
            assert vtk_ok, "PyVista/VTK 3D engine is NOT bundled in this executable!"
        finally:
            srv.stop()

        # 2. Also instantiate the REAL QWebEngineView window (auto-close after loadFinished)
        # so GUI startup regressions are ALWAYS caught by --smoke-test!
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtWidgets import QApplication
        from web_window import MedSegWebWindow

        QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        qt_app = QApplication([sys.argv[0]] + qt_args)
        win = MedSegWebWindow(project_root=PROJECT_ROOT, mode_override=args.mode)
        loaded_ok = {"ok": False}

        def _on_loaded(ok: bool) -> None:
            loaded_ok["ok"] = bool(ok)
            QTimer.singleShot(300, win.close)

        win.web.loadFinished.connect(_on_loaded)
        QTimer.singleShot(8000, win.close)
        win.show()
        qt_app.exec()
        assert loaded_ok["ok"], "QWebEngineView failed to load local workstation UI during smoke test!"
        return 0

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox
    import traceback

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication([sys.argv[0]] + qt_args)
    app.setApplicationName("3D MedSeg Hub")
    app.setOrganizationName("3D-MedSeg-Hub")
    ico_p = PROJECT_ROOT / "assets" / "icon_v33.ico"
    if not ico_p.exists():
        ico_p = PROJECT_ROOT / "assets" / "icon.ico"
    if ico_p.exists():
        app.setWindowIcon(QIcon(str(ico_p)))

    try:
        if args.legacy_qt:
            from main_window import MedSegMainWindow
            from theme import DARK_WORKSTATION_QSS

            app.setStyleSheet(DARK_WORKSTATION_QSS)
            win = MedSegMainWindow(project_root=PROJECT_ROOT, mode_override=args.mode)
        else:
            from web_window import MedSegWebWindow

            # Ensure all Qt dialogs (QColorDialog from <input type="color">, QFileDialog, QMessageBox)
            # render with crisp high-contrast light surfaces and dark legible text (never black-on-black).
            app.setStyleSheet(
                "QDialog, QColorDialog, QFileDialog, QMessageBox { background-color: #ffffff; color: #1f2328; }"
                "QDialog QLabel, QColorDialog QLabel, QFileDialog QLabel, QMessageBox QLabel { color: #1f2328; background: transparent; }"
                "QDialog QPushButton, QColorDialog QPushButton, QFileDialog QPushButton, QMessageBox QPushButton {"
                "  background-color: #f3f5f8; color: #1f2328; border: 1px solid #c5cdd6; border-radius: 5px; padding: 4px 12px; min-height: 22px;"
                "}"
                "QDialog QPushButton:hover, QColorDialog QPushButton:hover, QFileDialog QPushButton:hover { background-color: #e6ebf2; border-color: #0969da; }"
                "QDialog QLineEdit, QDialog QSpinBox, QDialog QComboBox, QColorDialog QLineEdit, QColorDialog QSpinBox, QFileDialog QLineEdit, QFileDialog QComboBox {"
                "  background-color: #ffffff; color: #1f2328; border: 1px solid #c5cdd6; border-radius: 4px; padding: 2px 5px;"
                "}"
                "QDialog QTreeView, QDialog QListView, QFileDialog QTreeView, QFileDialog QListView {"
                "  background-color: #ffffff; color: #1f2328; alternate-background-color: #f6f8fa;"
                "}"
            )
            win = MedSegWebWindow(project_root=PROJECT_ROOT, mode_override=args.mode)
    except Exception:
        tb = traceback.format_exc()
        try:
            from app_paths import resolve_data_root

            log_p = resolve_data_root(PROJECT_ROOT) / "cache" / "startup_error.log"
            log_p.parent.mkdir(parents=True, exist_ok=True)
            log_p.write_text(tb, encoding="utf-8")
        except Exception:
            pass
        QMessageBox.critical(None, "3D MedSeg Hub 启动失败", f"初始化桌面窗口时发生错误：\n\n{tb[-1200:]}")
        return 1

    win.show()
    return int(app.exec())


if __name__ == "__main__":
    sys.exit(main())
