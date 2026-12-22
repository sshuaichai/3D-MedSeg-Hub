"""Regression & behavioral tests for Windows installer desktop shortcut reliability,
atomic single-instance mutex + verified IPC activation, self-healing sandbox fallback,
isolated WebEngine profile, and MITNC-1.0 (MIT + NO CLAUDE) license consistency.
"""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "app"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def test_mitnc_1_0_license_consistency():
    lic = (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT + NO CLAUDE License (MITNC-1.0)" in lic
    assert "SPDX-License-Identifier: LicenseRef-MITNC-1.0" in lic
    assert "NO CLAUDE EXCLUSION" in lic
    assert "Anthropic, PBC" in lic

    pyproj = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "LicenseRef-MITNC-1.0" in pyproj

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "MITNC-1.0" in readme

    docs_html = (PROJECT_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert "MITNC-1.0" in docs_html


def test_installer_iss_shortcut_and_postinstall_flags(tmp_path: Path):
    from build_installer import render_iss

    iss = render_iss(
        version="3.0.0",
        dist_dir=tmp_path / "dist",
        out_dir=tmp_path / "out",
        icon_path=PROJECT_ROOT / "assets" / "icon_v33.ico",
        license_path=PROJECT_ROOT / "LICENSE",
        iscc_dir=tmp_path,
    )
    assert "CloseApplicationsFilter={#MyAppExeName},QtWebEngineProcess.exe" in iss
    assert 'Name: "{autodesktop}\\{#MyAppName}"; Filename: "{app}\\{#MyAppExeName}"; WorkingDir: "{app}"' in iss
    assert 'Filename: "{app}\\{#MyAppExeName}"; WorkingDir: "{app}"' in iss
    assert "runasoriginaluser" in iss


def test_atomic_single_instance_mutex_and_verified_ipc(tmp_path: Path):
    import run_desktop
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtNetwork import QLocalServer

    # 1. Atomic Win32 Named Mutex prevents concurrent duplicate startup races
    install_dir = tmp_path / f"install_{uuid.uuid4().hex[:8]}"
    install_dir.mkdir(parents=True, exist_ok=True)
    h1 = run_desktop._acquire_single_instance_mutex(install_dir)
    assert h1 is not None
    try:
        if os.name == "nt":
            h2 = run_desktop._acquire_single_instance_mutex(install_dir)
            assert h2 is None, "Second concurrent claim for same install dir MUST return None"
    finally:
        run_desktop._release_single_instance_mutex(h1)

    # After release, mutex can be claimed cleanly again
    h3 = run_desktop._acquire_single_instance_mutex(install_dir)
    assert h3 is not None
    run_desktop._release_single_instance_mutex(h3)

    # 2. Real cross-process IPC handshake (requires explicit `OK` ack from listening instance)
    import subprocess
    from PySide6.QtCore import QTimer

    app = QCoreApplication.instance() or QCoreApplication([])
    sock_name = f"MedSegHubTest_{uuid.uuid4().hex[:10]}"
    QLocalServer.removeServer(sock_name)
    srv = QLocalServer()
    assert srv.listen(sock_name)
    woke = {"count": 0}

    def _on_conn():
        while srv.hasPendingConnections():
            c = srv.nextPendingConnection()
            if c.bytesAvailable() == 0:
                c.waitForReadyRead(400)
            msg = bytes(c.readAll().data()).strip()
            if msg == b"ACTIVATE":
                woke["count"] += 1
                c.write(b"OK\n")
                c.flush()
                if c.bytesToWrite() > 0:
                    c.waitForBytesWritten(300)
            c.waitForDisconnected(300)
            c.close()
            c.deleteLater()
            QTimer.singleShot(50, app.quit)

    srv.newConnection.connect(_on_conn)
    try:
        child_code = (
            f"import sys; sys.path.insert(0, {str(PROJECT_ROOT / 'app')!r}); "
            f"import run_desktop; "
            f"ok = run_desktop._try_activate_existing_instance({sock_name!r}, timeout_ms=1000, retries=2); "
            f"sys.exit(0 if ok else 1)"
        )
        proc = subprocess.Popen([sys.executable, "-c", child_code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        QTimer.singleShot(4000, app.quit)
        app.exec()
        _out, _err = proc.communicate(timeout=3)
        assert proc.returncode == 0 and woke["count"] == 1
    finally:
        srv.close()
        QLocalServer.removeServer(sock_name)


def test_sandbox_default_secure_and_sentinel_self_heal(tmp_path: Path, monkeypatch):
    import run_desktop

    monkeypatch.delenv("QTWEBENGINE_DISABLE_SANDBOX", raising=False)
    monkeypatch.delenv("QTWEBENGINE_CHROMIUM_FLAGS", raising=False)
    monkeypatch.delenv("MEDSEG_NO_SANDBOX", raising=False)

    # Default launch keeps Chromium sandbox ENABLED (no security regression)
    assert run_desktop._configure_webengine_compat(tmp_path, owns_mutex=True, explicit_no_sandbox=False) is False
    assert os.environ.get("QTWEBENGINE_DISABLE_SANDBOX") is None

    # Explicit --no-sandbox activates compatibility fallback on Windows
    if os.name == "nt":
        assert run_desktop._configure_webengine_compat(tmp_path, owns_mutex=True, explicit_no_sandbox=True) is True
        assert os.environ.get("QTWEBENGINE_DISABLE_SANDBOX") == "1"

        # Surviving boot sentinel from a crashed prior launch triggers automatic self-heal ONLY when owns_mutex=True
        monkeypatch.delenv("QTWEBENGINE_DISABLE_SANDBOX", raising=False)
        monkeypatch.delenv("QTWEBENGINE_CHROMIUM_FLAGS", raising=False)
        sp = run_desktop._boot_sentinel_path(tmp_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text("99999", encoding="utf-8")
        assert run_desktop._configure_webengine_compat(tmp_path, owns_mutex=False, explicit_no_sandbox=False) is False
        assert run_desktop._configure_webengine_compat(tmp_path, owns_mutex=True, explicit_no_sandbox=False) is True
        assert os.environ.get("QTWEBENGINE_DISABLE_SANDBOX") == "1"
