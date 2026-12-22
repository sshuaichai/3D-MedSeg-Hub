"""
Native PySide6 QWebEngineView Desktop Shell hosting the Codex/Astra v3.0 Frontend
with QWebChannel native Windows file/folder pickers and drag-and-drop bridge.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEvent, QEventLoop, QObject, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QDialog, QFileDialog, QMainWindow, QWidget

_FILE_FILTERS = {
    "image": "医学影像 (*.nii.gz *.nii *.nrrd *.mha *.mhd *.dcm *.png *.jpg *.jpeg *.bmp *.tif *.tiff);;所有文件 (*.*)",
    "mask": "分割标签 (*.nii.gz *.nii *.nrrd *.mha *.mhd);;所有文件 (*.*)",
    "multi_files": "医学影像与分割标签 (*.nii.gz *.nii *.nrrd *.mha *.mhd);;所有文件 (*.*)",
    "zip": "权重包 (*.zip *.segpkg);;所有文件 (*.*)",
}
_DIALOG_TITLES = {
    "image": "选择医学影像文件（支持 3D 体积 / DICOM / 2D 超声）",
    "mask": "选择已有分割标签文件（叠加显示到当前影像）",
    "multi_files": "同时选择多个医学影像或分割标签文件（可按住 Ctrl/Shift 多选）",
    "dicom": "选择 DICOM 序列文件夹（只读，不修改原文件）",
    "batch": "选择批量医学影像文件夹（自动扫描 DICOM 序列 / NIfTI / 超声图像，只读）",
    "output": "选择分割标签输出目录（留空则使用默认 3D-MedSeg-Hub/outputs）",
    "zip": "选择离线权重包",
}


class NativeBridge(QObject):
    """Non-blocking QWebChannel bridge (prevents Win32 native modal dialog deadlocks)."""

    picked = Signal(str, str)

    def __init__(self, parent_window: QMainWindow):
        super().__init__(parent_window)
        self._win = parent_window
        self._dialog_open = False
        self._dlg: Optional[QFileDialog] = None

    @Slot(str, str)
    def pick(self, request_id: str, kind: str) -> None:
        if self._dialog_open:
            self.picked.emit(request_id, "")
            return
        self._dialog_open = True
        QTimer.singleShot(0, lambda: self._show_dialog(request_id, kind))

    def _show_dialog(self, request_id: str, kind: str) -> None:
        try:
            d = QFileDialog(self._win, _DIALOG_TITLES.get(kind, "选择路径"))
            self._dlg = d
            d.setOptions(
                QFileDialog.Option.DontUseNativeDialog
                | QFileDialog.Option.DontUseCustomDirectoryIcons
            )
            is_folder = kind in ("batch", "dicom", "output")
            is_multi = kind == "multi_files"
            if is_folder:
                d.setFileMode(QFileDialog.FileMode.Directory)
            elif is_multi:
                d.setFileMode(QFileDialog.FileMode.ExistingFiles)
            else:
                d.setFileMode(QFileDialog.FileMode.ExistingFile)
            d.setOption(QFileDialog.Option.ShowDirsOnly, is_folder)
            if not is_folder:
                d.setNameFilter(_FILE_FILTERS.get(kind, "所有文件 (*.*)"))
            d.finished.connect(lambda rc, multi=is_multi: self._finish_dialog(request_id, rc, multi=multi))
            QDialog.open(d)
        except Exception:
            logging.exception("File/folder picker failed")
            self._finish_dialog(request_id, 0)

    def _finish_dialog(self, request_id: str, rc: int, multi: bool = False) -> None:
        d = self._dlg
        selected = d.selectedFiles() if (d is not None and rc == int(QDialog.DialogCode.Accepted)) else []
        self._dlg = None
        self._dialog_open = False
        if d is not None:
            d.deleteLater()
        if multi:
            self.picked.emit(request_id, json.dumps(selected, ensure_ascii=False) if selected else "")
        else:
            self.picked.emit(request_id, selected[0] if selected else "")

    @Slot(str)
    def openLocalPath(self, path: str) -> None:
        p = Path(path)
        if p.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.resolve())))

    @Slot(str)
    def openFolder(self, path: str) -> None:
        p = Path(path)
        if not p.exists():
            return
        if os.name == "nt":
            subprocess.Popen(["explorer", str(p.resolve())])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.resolve())))

    @Slot(str, result=bool)
    def saveSession(self, payload_json: str) -> bool:
        """Immediately persist UI session state to cache/last_session.json without waiting for window close."""
        try:
            payload = json.loads(payload_json or "{}")
            if isinstance(payload, dict) and hasattr(self._win, "local_server"):
                self._win.local_server.state.save_last_session(payload)
                return True
        except Exception:
            logging.exception("NativeBridge.saveSession failed")
        return False

    @Slot(int)
    def quitForUpdate(self, attempt_id: int) -> None:
        """Gracefully close desktop shell ONLY if the exact launched upgrade attempt is still active."""
        def _maybe_close(expected_id: int = int(attempt_id)) -> None:
            try:
                srv = getattr(self._win, "local_server", None)
                if srv is None:
                    return
                st = srv.state
                with st.lock:
                    still_valid = bool(
                        getattr(st, "upgrade_in_progress", False)
                        and getattr(st, "upgrade_launched", False)
                        and getattr(st, "upgrade_attempt_id", 0) == expected_id
                    )
                    if not still_valid:
                        return
                    st.shutdown_for_upgrade = True
            except Exception:
                return
            closed = False
            try:
                closed = bool(self._win.close())
            except Exception:
                closed = False
            if not closed:
                with st.lock:
                    if getattr(st, "upgrade_attempt_id", 0) == expected_id:
                        st.shutdown_for_upgrade = False
                        if getattr(st, "upgrade_exited", False):
                            st.upgrade_in_progress = False
                            st.upgrade_launched = False

        QTimer.singleShot(350, _maybe_close)


class _LocalOnlyWebPage(QWebEnginePage):
    """Strictly pin the privileged WebChannel view to the exact local server origin."""

    def __init__(self, allowed_origin: QUrl, profile: Optional[QWebEngineProfile] = None, parent=None):
        if profile is not None:
            super().__init__(profile, parent)
        else:
            super().__init__(parent)
        self._allowed_origin = QUrl(allowed_origin)

    def is_trusted_origin(self, url: QUrl) -> bool:
        return (
            url.scheme().lower() == self._allowed_origin.scheme().lower()
            and url.host().lower() == self._allowed_origin.host().lower()
            and url.port() == self._allowed_origin.port()
        )

    def acceptNavigationRequest(self, url: QUrl, nav_type, is_main_frame: bool) -> bool:
        if not is_main_frame:
            return self.is_trusted_origin(url) or url.scheme().lower() in ("about", "data", "blob")
        if self.is_trusted_origin(url):
            return True
        # Open external http(s) links outside the privileged WebChannel shell; block file:// drops
        if url.scheme().lower() in ("http", "https"):
            QDesktopServices.openUrl(url)
        return False


class _DropAwareWebView(QWebEngineView):
    """
    QWebEngineView subclass that intercepts OS file/folder drag-and-drop on both
    the view and its internal Chromium render child QWidgets, forwarding local paths
    cleanly to the host window instead of letting Chromium swallow or navigate to them.
    """

    def __init__(self, parent: MedSegWebWindow):
        super().__init__(parent)
        self._host = parent
        self._scan_scheduled = False
        self.setAcceptDrops(True)
        self.installEventFilter(self)
        QTimer.singleShot(0, self._install_on_child_widgets)

    def _install_on_child_widgets(self) -> None:
        self._scan_scheduled = False
        try:
            # IMPORTANT: Restrict strictly to QWidget descendants (never QObject, e.g. QWebEnginePage!)
            # and run deferred after construction so Shiboken6 never wraps a half-constructed QObject.
            for ch in self.findChildren(QWidget):
                try:
                    ch.setAcceptDrops(True)
                    ch.installEventFilter(self)
                except Exception:
                    pass
        except Exception:
            pass

    def _has_local_files(self, event) -> bool:
        try:
            md = event.mimeData()
            return bool(md and md.hasUrls() and any(u.isLocalFile() for u in md.urls()))
        except Exception:
            return False

    def _handle_drop_event(self, event) -> bool:
        if not self._has_local_files(event):
            return False
        event.acceptProposedAction()
        self._host._set_drag_overlay(False)
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile() and u.toLocalFile()]
        if paths:
            self._host._dispatch_native_drop(paths)
        return True

    def eventFilter(self, watched, event) -> bool:
        etype = event.type()
        if etype == QEvent.Type.ChildAdded:
            # Do NOT call event.child() synchronously here: in PySide6/Shiboken6, ChildAdded
            # fires during C++ QObject::QObject(parent) before subclass vtables are ready!
            if not self._scan_scheduled:
                self._scan_scheduled = True
                QTimer.singleShot(0, self._install_on_child_widgets)
            return False
        if etype == QEvent.Type.DragEnter:
            if self._has_local_files(event):
                event.acceptProposedAction()
                self._host._set_drag_overlay(True)
                return True
        elif etype == QEvent.Type.DragMove:
            if self._has_local_files(event):
                event.acceptProposedAction()
                return True
        elif etype == QEvent.Type.DragLeave:
            self._host._set_drag_overlay(False)
            return False
        elif etype == QEvent.Type.Drop:
            if self._handle_drop_event(event):
                return True
        return super().eventFilter(watched, event)

    def dragEnterEvent(self, event) -> None:
        if self._has_local_files(event):
            event.acceptProposedAction()
            self._host._set_drag_overlay(True)
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if self._has_local_files(event):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dragLeaveEvent(self, event) -> None:
        self._host._set_drag_overlay(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        if self._handle_drop_event(event):
            return
        super().dropEvent(event)


class MedSegWebWindow(QMainWindow):
    """Native desktop window wrapping the local HTTP server & Astra-designed Web UI."""

    def __init__(
        self,
        project_root: Path,
        mode_override: Optional[str] = None,
        local_server=None,
        ephemeral_profile: bool = False,
        boot_sentinel: Optional[Path] = None,
    ):
        super().__init__()
        self.project_root = Path(project_root).resolve()
        self._boot_sentinel = boot_sentinel

        backend_dir = str(self.project_root / "backend")
        scripts_dir = str(self.project_root / "scripts")
        for d in (backend_dir, scripts_dir):
            if d not in sys.path:
                sys.path.insert(0, d)

        if local_server is not None:
            self.local_server = local_server
            self.server_url = local_server.url
        else:
            from local_server import LocalWorkstationServer

            self.local_server = LocalWorkstationServer(self.project_root, mode_override=mode_override)
            self.server_url = self.local_server.start()

        self.setWindowTitle("3D MedSeg Hub v3.1.0 — 临床医学影像 3D 智能分割工作站")
        ico_p = self.project_root / "assets" / "icon_v33.ico"
        if not ico_p.exists():
            ico_p = self.project_root / "assets" / "icon.ico"
        png_p = self.project_root / "assets" / "icon.png"
        if ico_p.exists():
            self.setWindowIcon(QIcon(str(ico_p)))
        elif png_p.exists():
            self.setWindowIcon(QIcon(str(png_p)))
        self.resize(1520, 920)
        self.setAcceptDrops(True)

        self._page_ready = False
        self._pending_drops: list[list[str]] = []
        self._trusted_origin = QUrl(self.server_url)

        # Dedicated per-install WebEngine profile inside this install's writable cache_root
        # (prevents Chromium defaultProfile LOCK deadlocks across separate install directories).
        # Smoke tests and multi-instance mode use an off-the-record profile so they never lock disk storage.
        self._web_profile: Optional[QWebEngineProfile] = None
        if ephemeral_profile:
            self._web_profile = QWebEngineProfile(self)
        else:
            try:
                prof_dir = (self.local_server.state.cache_root / "webengine_profile").resolve()
                prof_dir.mkdir(parents=True, exist_ok=True)
                prof = QWebEngineProfile(f"MedSegProfile_{os.getpid()}", self)
                prof.setPersistentStoragePath(str(prof_dir / "storage"))
                prof.setCachePath(str(prof_dir / "http_cache"))
                prof.setHttpCacheType(QWebEngineProfile.HttpCacheType.DiskHttpCache)
                self._web_profile = prof
            except Exception:
                logging.exception("Failed to initialize isolated QWebEngineProfile; falling back to off-the-record profile")
                self._web_profile = QWebEngineProfile(self)

        self.web = _DropAwareWebView(self)
        self.web.setObjectName("medsegWebView")
        self._trusted_page = _LocalOnlyWebPage(self._trusted_origin, self._web_profile, self.web)
        self.web.setPage(self._trusted_page)
        self.web.loadStarted.connect(self._on_web_load_started)
        self.web.loadFinished.connect(self._on_web_load_finished)
        # Strictly scope dark canvas background to QWebEngineView itself so child QColorDialog / QFileDialog never inherit black backgrounds
        self.web.setStyleSheet("QWebEngineView#medsegWebView { background-color: #080d15; }")
        self.web.page().setBackgroundColor(Qt.black)
        settings = self.web.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)

        self.channel = QWebChannel(self.web.page())
        self.bridge = NativeBridge(self)
        self.channel.registerObject("medsegBridge", self.bridge)
        self.web.page().setWebChannel(self.channel)

        self.setCentralWidget(self.web)
        self.web.setUrl(self._trusted_origin)

    def _on_web_load_started(self) -> None:
        self._page_ready = False

    def _on_web_load_finished(self, ok: bool) -> None:
        self._page_ready = bool(ok and self._trusted_page.is_trusted_origin(self.web.url()))
        if self._page_ready:
            if self._boot_sentinel is not None:
                try:
                    self._boot_sentinel.unlink(missing_ok=True)
                except Exception:
                    pass
                self._boot_sentinel = None
            self.web._install_on_child_widgets()
            if self._pending_drops:
                queued = self._pending_drops[:]
                self._pending_drops.clear()
                for paths in queued:
                    self._dispatch_native_drop(paths)

    def _is_trusted_loaded(self) -> bool:
        return bool(self._page_ready and self._trusted_page.is_trusted_origin(self.web.url()))

    def _set_drag_overlay(self, active: bool) -> None:
        if not self._is_trusted_loaded():
            return
        flag = "true" if active else "false"
        try:
            self.web.page().runJavaScript(f"if (window.__onNativeDragState) window.__onNativeDragState({flag});")
        except Exception:
            pass

    def _dispatch_native_drop(self, paths: list) -> None:
        if not paths:
            return
        if not self._is_trusted_loaded():
            self._pending_drops.append(list(paths))
            return
        js_payload = json.dumps(paths, ensure_ascii=False)
        self.web.page().runJavaScript(f"if (window.__onNativeDrop) window.__onNativeDrop({js_payload});")

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls() and any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()
            self._set_drag_overlay(True)

    def dragLeaveEvent(self, event) -> None:
        self._set_drag_overlay(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        self._set_drag_overlay(False)
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile() and u.toLocalFile()]
        if paths:
            event.acceptProposedAction()
            self._dispatch_native_drop(paths)

    def bring_to_front(self) -> None:
        """Restore minimized/background window and force focus when re-activated via desktop shortcut."""
        try:
            self.setWindowState((self.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive)
            self.show()
            self.raise_()
            self.activateWindow()
            if os.name == "nt":
                import ctypes

                hwnd = int(self.winId())
                ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        # Orderly shutdown (even before page finish) is NOT a Chromium crash — clear boot sentinel.
        if self._boot_sentinel is not None:
            try:
                self._boot_sentinel.unlink(missing_ok=True)
            except Exception:
                pass
            self._boot_sentinel = None
        # Synchronously pull and persist latest session state before stopping the local server.
        # Every discrete UI action is also persisted immediately via NativeBridge.saveSession(),
        # and this verified snapshot guarantees any pending DOM edits are flushed before shutdown.
        saved_ok = False
        for timeout_ms in (1000, 400):
            try:
                loop = QEventLoop()
                captured = {"done": False, "raw": ""}

                def _on_js(res) -> None:
                    captured["done"] = True
                    captured["raw"] = "" if res is None else str(res)
                    if loop.isRunning():
                        loop.quit()

                timer = QTimer(self)
                timer.setSingleShot(True)
                timer.timeout.connect(loop.quit)
                timer.start(timeout_ms)
                self.web.page().runJavaScript(
                    "window.__collectSessionPayload ? JSON.stringify(window.__collectSessionPayload()) : ''",
                    _on_js,
                )
                loop.exec()
                timer.stop()
                if captured["done"]:
                    if captured["raw"] and captured["raw"] != "null":
                        payload = json.loads(captured["raw"])
                        if isinstance(payload, dict):
                            self.local_server.state.save_last_session(payload)
                    saved_ok = True
                    break
            except Exception:
                logging.exception("closeEvent session snapshot failed (timeout=%dms)", timeout_ms)
        if not saved_ok:
            logging.warning(
                "closeEvent JS session snapshot timed out; relying on last acknowledged session file: %s",
                getattr(self.local_server.state, "session_file", ""),
            )
        try:
            self.local_server.stop()
        except Exception:
            pass
        # Synchronously tear down QWebEngineView and its QWebEnginePage BEFORE QWebEngineProfile
        # is destroyed so Qt never emits "Release of profile requested" and Chromium exits cleanly.
        try:
            if hasattr(self, "web") and self.web is not None:
                self.web.stop()
                self.web.setUrl(QUrl("about:blank"))
                if hasattr(self, "_trusted_page") and self._trusted_page is not None:
                    self._trusted_page.setWebChannel(None)
                self.takeCentralWidget()
                self.web.setParent(None)
                try:
                    import shiboken6

                    if hasattr(self, "_trusted_page") and self._trusted_page is not None:
                        shiboken6.delete(self._trusted_page)
                        self._trusted_page = None
                    shiboken6.delete(self.web)
                    self.web = None
                except Exception:
                    if hasattr(self, "_trusted_page") and self._trusted_page is not None:
                        self._trusted_page.deleteLater()
                        self._trusted_page = None
                    self.web.deleteLater()
                    self.web = None
        except Exception:
            pass
        super().closeEvent(event)
