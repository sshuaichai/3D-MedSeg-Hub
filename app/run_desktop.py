"""
3D MedSeg Hub v3.0 — 原生独立桌面软件启动入口。
默认启动 Codex/Astra 设计的现代玻璃感 QWebEngineView 工作站；
内置原子命名互斥锁单实例唤醒（防桌面快捷方式二次双击死锁）、
秒开启动闪屏 + 后台异步引擎初始化、以及 WebEngine 沙盒异常自愈回退；
支持 --legacy-qt 回退经典 Qt 界面，--no-sandbox 兼容模式，--smoke-test 端到端冒烟验证。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional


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

# Ensure deterministic working directory when launched from Desktop .lnk / Start Menu / Inno Setup [Run]
if getattr(sys, "frozen", False):
    try:
        os.chdir(str(PROJECT_ROOT))
    except Exception:
        pass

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


def _boot_sentinel_path(project_root: Path) -> Path:
    from app_paths import resolve_data_root

    return resolve_data_root(project_root) / "cache" / ".webengine_boot_pending"


def _configure_webengine_compat(
    project_root: Path,
    owns_mutex: bool = True,
    explicit_no_sandbox: bool = False,
) -> bool:
    """
    Keep Chromium sandbox ENABLED by default for security.
    Only disable sandbox as an explicit compatibility fallback when:
      1) user passes `--no-sandbox` (`explicit_no_sandbox=True`) or sets `MEDSEG_NO_SANDBOX=1`, OR
      2) primary mutex ownership is confirmed (`owns_mutex=True`) AND a previous launch
         crashed/hung inside Chromium before the local UI loaded (surviving `.webengine_boot_pending`).
    Returns True if sandbox fallback was activated.
    """
    if os.name != "nt":
        return False
    explicit = bool(explicit_no_sandbox) or (os.environ.get("MEDSEG_NO_SANDBOX", "").strip() in ("1", "true", "yes"))
    prior_crash = False
    if owns_mutex:
        try:
            sp = _boot_sentinel_path(project_root)
            if sp.is_file():
                prior_crash = True
        except Exception:
            pass
    if explicit or prior_crash:
        os.environ["QTWEBENGINE_DISABLE_SANDBOX"] = "1"
        cur_flags = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "").strip()
        if "--disable-gpu-sandbox" not in cur_flags:
            os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = f"{cur_flags} --disable-gpu-sandbox".strip()
        return True
    return False


def _instance_key(project_root: Path) -> str:
    norm = str(Path(project_root).resolve()).lower().encode("utf-8", errors="ignore")
    return hashlib.sha1(norm).hexdigest()[:12]


def _instance_socket_name(project_root: Path) -> str:
    return f"MedSegHub3D_{_instance_key(project_root)}"


def _acquire_single_instance_mutex(project_root: Path) -> Optional[int]:
    """
    Atomically claim a per-install Windows named mutex.
    Returns the Win32 HANDLE (>0) if this process is the primary owner, `0` on non-Windows,
    or `None` if another instance already owns the mutex (ERROR_ALREADY_EXISTS).
    Raises OSError if CreateMutexW fails unexpectedly (never proceeds unowned).
    """
    if os.name != "nt":
        return 0
    import ctypes

    ERROR_ALREADY_EXISTS = 183
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    k32.CreateMutexW.restype = ctypes.c_void_p
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_bool

    mutex_name = f"Local\\MedSegHub3D_Mutex_{_instance_key(project_root)}"
    handle = k32.CreateMutexW(None, False, mutex_name)
    if not handle:
        err_code = ctypes.get_last_error()
        raise OSError(err_code, f"CreateMutexW failed for {mutex_name} (winerr={err_code})")
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        k32.CloseHandle(handle)
        return None
    return int(handle)


def _release_single_instance_mutex(handle: Optional[int]) -> None:
    if os.name != "nt" or not handle:
        return
    try:
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_bool
        k32.CloseHandle(ctypes.c_void_p(handle))
    except Exception:
        pass


def _try_activate_existing_instance(server_name: str, timeout_ms: int = 500, retries: int = 1) -> bool:
    """Connect to the primary instance's IPC socket, send ACTIVATE, and verify explicit `OK` acknowledgement."""
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtNetwork import QLocalSocket

    _tmp_app = None
    if QCoreApplication.instance() is None:
        _tmp_app = QCoreApplication([])

    for attempt in range(max(1, int(retries))):
        try:
            sock = QLocalSocket()
            sock.connectToServer(server_name)
            if sock.waitForConnected(timeout_ms):
                sock.write(b"ACTIVATE\n")
                sock.flush()
                if sock.bytesToWrite() > 0:
                    sock.waitForBytesWritten(timeout_ms)
                if sock.bytesAvailable() > 0 or sock.waitForReadyRead(timeout_ms):
                    reply = bytes(sock.readAll().data()).strip()
                    sock.disconnectFromServer()
                    if reply == b"OK":
                        return True
                else:
                    sock.disconnectFromServer()
        except Exception:
            pass
        if attempt + 1 < retries:
            time.sleep(0.25)
    return False


def _create_splash_widget(project_root: Path):
    """Instant (<150ms) dark studio splash card shown while VTK/PyVista/LocalServer initialize off the UI thread."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

    card = QWidget(
        None,
        Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint,
    )
    card.setFixedSize(460, 148)
    card.setStyleSheet(
        "QWidget { background-color: #0d131c; color: #e6edf3; font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif; }"
        "QFrame#splashFrame { background-color: #0d131c; border: 1px solid #2b3c4d; border-radius: 10px; }"
        "QProgressBar { background-color: #16202c; border: 1px solid #253445; border-radius: 3px; height: 6px; text-align: center; }"
        "QProgressBar::chunk { background-color: #38bdf8; border-radius: 3px; }"
    )
    outer = QVBoxLayout(card)
    outer.setContentsMargins(0, 0, 0, 0)
    frame = QFrame(card)
    frame.setObjectName("splashFrame")
    outer.addWidget(frame)

    lay = QVBoxLayout(frame)
    lay.setContentsMargins(20, 18, 20, 16)
    lay.setSpacing(10)

    top = QHBoxLayout()
    top.setSpacing(14)
    icon_lbl = QLabel(frame)
    icon_lbl.setFixedSize(56, 56)
    for cand in ("icon.png", "icon_v33.ico", "icon.ico"):
        ip = project_root / "assets" / cand
        if ip.is_file():
            pm = QPixmap(str(ip))
            if not pm.isNull():
                icon_lbl.setPixmap(
                    pm.scaled(56, 56, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
                break
    top.addWidget(icon_lbl)

    txt = QVBoxLayout()
    txt.setSpacing(4)
    title = QLabel("3D MedSeg Hub v3.1.0", frame)
    title.setStyleSheet("font-size: 18px; font-weight: 600; color: #f0f6fc;")
    sub = QLabel("临床医学影像 3D 智能分割与电影级重建工作站", frame)
    sub.setStyleSheet("font-size: 12px; color: #8b9bb0;")
    status = QLabel("正在初始化三维渲染与医学影像引擎，请稍候...", frame)
    status.setObjectName("splashStatus")
    status.setStyleSheet("font-size: 11.5px; color: #58a6ff;")
    txt.addWidget(title)
    txt.addWidget(sub)
    txt.addWidget(status)
    top.addLayout(txt, 1)
    lay.addLayout(top)

    bar = QProgressBar(frame)
    bar.setRange(0, 0)
    bar.setTextVisible(False)
    lay.addWidget(bar)
    return card


def main() -> int:
    parser = argparse.ArgumentParser(description="3D MedSeg Hub v3.0 Desktop Client")
    parser.add_argument("--mode", choices=["docker", "local_subprocess"], default=None)
    parser.add_argument("--legacy-qt", action="store_true", help="Launch legacy pure Qt widget UI")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-multi", action="store_true", help="Allow launching multiple concurrent desktop windows")
    parser.add_argument("--no-sandbox", action="store_true", help="Compatibility fallback: disable Chromium WebEngine sandbox")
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
        win = MedSegWebWindow(project_root=PROJECT_ROOT, mode_override=args.mode, ephemeral_profile=True)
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

    from PySide6.QtCore import QEventLoop, Qt, QThread, Signal
    from PySide6.QtGui import QIcon
    from PySide6.QtNetwork import QLocalServer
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

    # Atomic single-instance ownership check BEFORE constructing Qt WebEngine or touching profiles.
    sock_name = _instance_socket_name(PROJECT_ROOT)
    mutex_handle: Optional[int] = None
    if not args.allow_multi:
        try:
            mutex_handle = _acquire_single_instance_mutex(PROJECT_ROOT)
        except OSError as exc:
            QMessageBox.critical(None, "3D MedSeg Hub 启动失败", f"无法创建单实例互斥锁，已中止启动：\n{exc}")
            return 1
        if mutex_handle is None:
            # Another instance atomically owns this install directory — wake it cleanly (retrying while it initializes).
            activated = _try_activate_existing_instance(sock_name, timeout_ms=500, retries=8)
            if not activated:
                QMessageBox.information(
                    None,
                    "3D MedSeg Hub 已在运行",
                    "检测到当前安装目录已有 3D MedSeg Hub 实例正在运行或启动中。\n"
                    "请查看任务栏窗口；若旧进程异常卡住，可在任务管理器结束 3D_MedSeg_Hub.exe 后重试。",
                )
            return 0

    active_win: dict = {"ref": None}
    splash = _create_splash_widget(PROJECT_ROOT)

    ipc_server: Optional[QLocalServer] = None

    def _on_ipc_connection() -> None:
        if ipc_server is None:
            return
        while ipc_server.hasPendingConnections():
            conn = ipc_server.nextPendingConnection()
            if conn is None:
                continue
            try:
                if conn.bytesAvailable() == 0:
                    conn.waitForReadyRead(250)
                msg = bytes(conn.readAll().data()).strip()
                if msg != b"ACTIVATE":
                    continue
                conn.write(b"OK\n")
                conn.flush()
                if conn.bytesToWrite() > 0:
                    conn.waitForBytesWritten(250)
                conn.waitForDisconnected(250)
            except Exception:
                continue
            finally:
                conn.close()
                conn.deleteLater()
            w = active_win.get("ref")
            if w is not None and hasattr(w, "bring_to_front"):
                w.bring_to_front()
            elif splash.isVisible():
                splash.raise_()
                splash.activateWindow()

    # Bind & connect IPC listener BEFORE showing splash / pumping events so zero wakeups are lost!
    if not args.allow_multi:
        QLocalServer.removeServer(sock_name)
        srv_ipc = QLocalServer(app)
        srv_ipc.newConnection.connect(_on_ipc_connection)
        if srv_ipc.listen(sock_name):
            ipc_server = srv_ipc
        else:
            import logging

            logging.warning("Single-instance IPC listen failed for %s: %s", sock_name, srv_ipc.errorString())
            srv_ipc.close()
            srv_ipc.deleteLater()

    app.setQuitOnLastWindowClosed(False)
    splash.show()
    app.processEvents()

    def _write_startup_error(tb_text: str) -> None:
        try:
            from app_paths import resolve_data_root

            log_p = resolve_data_root(PROJECT_ROOT) / "cache" / "startup_error.log"
            log_p.parent.mkdir(parents=True, exist_ok=True)
            log_p.write_text(tb_text, encoding="utf-8")
        except Exception:
            pass

    started_srv = None
    sentinel_p: Optional[Path] = None
    try:
        if args.legacy_qt:
            from main_window import MedSegMainWindow
            from theme import DARK_WORKSTATION_QSS

            app.setStyleSheet(DARK_WORKSTATION_QSS)
            win = MedSegMainWindow(project_root=PROJECT_ROOT, mode_override=args.mode)
        else:
            # Initialize heavy backend imports (VTK/PyVista/SciPy/LocalWorkstationServer)
            # on a background thread so the splash UI never freezes or triggers "Not Responding".
            class _BackendInitThread(QThread):
                ready = Signal(object)
                failed = Signal(str)

                def __init__(self, parent=None):
                    super().__init__(parent)
                    self.server = None
                    self.error = None

                def run(self) -> None:
                    try:
                        from local_server import LocalWorkstationServer

                        srv = LocalWorkstationServer(PROJECT_ROOT, mode_override=args.mode)
                        srv.start()
                        self.server = srv
                        self.ready.emit(srv)
                    except Exception:
                        self.error = traceback.format_exc()
                        self.failed.emit(self.error)

            boot_res: dict = {"srv": None, "err": None, "done": False}
            wait_loop = QEventLoop()
            boot_thread = _BackendInitThread(app)

            def _on_boot_ok(srv) -> None:
                boot_res["srv"] = srv
                boot_res["done"] = True
                wait_loop.quit()

            def _on_boot_fail(tb_str: str) -> None:
                boot_res["err"] = tb_str
                boot_res["done"] = True
                wait_loop.quit()

            boot_thread.ready.connect(_on_boot_ok)
            boot_thread.failed.connect(_on_boot_fail)
            boot_thread.start()
            wait_loop.exec()
            # Always wait until worker thread finishes, and capture thread attributes directly
            # so even an early loop exit cannot leak a started server!
            boot_thread.wait()
            started_srv = boot_res["srv"] or boot_thread.server
            boot_err = boot_res["err"] or boot_thread.error

            if boot_err:
                raise RuntimeError(boot_err)
            if started_srv is None:
                raise RuntimeError("后台医学影像服务未完成初始化（启动被提前中止）。")

            # Configure Chromium sandbox compatibility ONLY AFTER atomic single-instance ownership is confirmed
            # (strictly gated on owns_mutex=(mutex_handle is not None), immune to argparse abbreviations),
            # and BEFORE QtWebEngineCore / web_window is imported.
            _configure_webengine_compat(
                PROJECT_ROOT,
                owns_mutex=(mutex_handle is not None),
                explicit_no_sandbox=bool(args.no_sandbox),
            )

            # Mark WebEngine boot sentinel (only in single-instance mode); cleared on page load OR orderly close.
            # If Chromium sandbox hangs/crashes on this host, next launch self-heals with sandbox fallback.
            if not args.allow_multi:
                try:
                    sentinel_p = _boot_sentinel_path(PROJECT_ROOT)
                    sentinel_p.parent.mkdir(parents=True, exist_ok=True)
                    sentinel_p.write_text(str(os.getpid()), encoding="utf-8")
                except Exception:
                    sentinel_p = None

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
            win = MedSegWebWindow(
                project_root=PROJECT_ROOT,
                mode_override=args.mode,
                local_server=started_srv,
                ephemeral_profile=bool(args.allow_multi),
                boot_sentinel=sentinel_p,
            )
    except Exception:
        splash.close()
        # Handled Python exception is NOT a Chromium sandbox crash — clear boot sentinel so
        # next launch keeps Chromium sandbox enabled.
        if sentinel_p is not None:
            try:
                sentinel_p.unlink(missing_ok=True)
            except Exception:
                pass
        if started_srv is not None:
            try:
                started_srv.stop()
            except Exception:
                pass
        tb = traceback.format_exc()
        _write_startup_error(tb)
        QMessageBox.critical(None, "3D MedSeg Hub 启动失败", f"初始化桌面窗口时发生错误：\n\n{tb[-1200:]}")
        if ipc_server is not None:
            try:
                ipc_server.close()
                QLocalServer.removeServer(sock_name)
            except Exception:
                pass
        _release_single_instance_mutex(mutex_handle)
        return 1

    active_win["ref"] = win
    app.setQuitOnLastWindowClosed(True)
    win.show()
    if hasattr(win, "bring_to_front"):
        win.bring_to_front()
    splash.close()
    splash.deleteLater()

    rc = int(app.exec())
    if ipc_server is not None:
        try:
            ipc_server.close()
            QLocalServer.removeServer(sock_name)
        except Exception:
            pass
    _release_single_instance_mutex(mutex_handle)
    return rc


if __name__ == "__main__":
    sys.exit(main())
