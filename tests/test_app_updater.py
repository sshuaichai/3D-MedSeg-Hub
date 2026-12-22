"""Unit, concurrency, and security tests for the in-app software auto-updater (`backend/app_updater.py`)."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def test_semver_exact_asset_pairing_and_url_validation():
    from app_updater import is_trusted_github_url, parse_semver, select_latest_software_release

    assert parse_semver("v3.1.0") == (3, 1, 0)
    assert parse_semver("3.2.5-rc1") == (3, 2, 5)
    assert parse_semver("weights-v1.0") == (0, 0, 0)

    assert is_trusted_github_url("https://github.com/sshuaichai/3D-MedSeg-Hub/releases/download/v3.2.0/3D-MedSeg-Hub-Setup-v3.2.0-Win64.exe")
    assert is_trusted_github_url("https://objects.githubusercontent.com/some/path")
    assert not is_trusted_github_url("http://github.com/sshuaichai/3D-MedSeg-Hub")
    assert not is_trusted_github_url("https://evil-mirror.example.com/setup.exe")

    releases = [
        # Weight-only release — MUST be ignored
        {
            "tag_name": "weights-backup-v1.0",
            "draft": False,
            "prerelease": False,
            "assets": [{"name": "model.segpkg.zip", "browser_download_url": "https://github.com/sshuaichai/3D-MedSeg-Hub/releases/download/weights-backup-v1.0/model.segpkg.zip"}],
        },
        # Mismatched installer version vs tag — MUST be rejected!
        {
            "tag_name": "v4.0.0",
            "draft": False,
            "prerelease": False,
            "assets": [
                {"name": "3D-MedSeg-Hub-Setup-v3.9.0-Win64.exe", "size": 500, "browser_download_url": "https://github.com/sshuaichai/3D-MedSeg-Hub/releases/download/v4.0.0/3D-MedSeg-Hub-Setup-v3.9.0-Win64.exe"},
                {"name": "3D-MedSeg-Hub-Setup-v3.9.0-Win64.exe.sha256", "size": 80, "browser_download_url": "https://github.com/sshuaichai/3D-MedSeg-Hub/releases/download/v4.0.0/3D-MedSeg-Hub-Setup-v3.9.0-Win64.exe.sha256"},
            ],
        },
        # Mismatched .sha256 filename — MUST be rejected!
        {
            "tag_name": "v3.9.0",
            "draft": False,
            "prerelease": False,
            "assets": [
                {"name": "3D-MedSeg-Hub-Setup-v3.9.0-Win64.exe", "size": 500, "browser_download_url": "https://github.com/sshuaichai/3D-MedSeg-Hub/releases/download/v3.9.0/3D-MedSeg-Hub-Setup-v3.9.0-Win64.exe"},
                {"name": "3D-MedSeg-Hub-Setup-v3.0.0-Win64.exe.sha256", "size": 80, "browser_download_url": "https://github.com/sshuaichai/3D-MedSeg-Hub/releases/download/v3.9.0/3D-MedSeg-Hub-Setup-v3.0.0-Win64.exe.sha256"},
            ],
        },
        # Untrusted html_url in metadata — MUST fall back to canonical GitHub tag URL
        {
            "tag_name": "v3.2.0",
            "name": "3D MedSeg Hub v3.2.0",
            "draft": False,
            "prerelease": False,
            "html_url": "javascript:alert(1)",
            "body": "In-app auto-update and faster 3D rendering.",
            "published_at": "2026-12-22T00:00:00Z",
            "assets": [
                {"name": "3D-MedSeg-Hub-Setup-v3.2.0-Win64.exe", "size": 495_000_000, "browser_download_url": "https://github.com/sshuaichai/3D-MedSeg-Hub/releases/download/v3.2.0/3D-MedSeg-Hub-Setup-v3.2.0-Win64.exe"},
                {"name": "3D-MedSeg-Hub-Setup-v3.2.0-Win64.exe.sha256", "size": 100, "browser_download_url": "https://github.com/sshuaichai/3D-MedSeg-Hub/releases/download/v3.2.0/3D-MedSeg-Hub-Setup-v3.2.0-Win64.exe.sha256"},
            ],
        },
    ]
    best = select_latest_software_release(releases)
    assert best is not None
    assert best["version"] == "3.2.0"
    assert best["asset_name"] == "3D-MedSeg-Hub-Setup-v3.2.0-Win64.exe"
    assert best["release_url"] == "https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/v3.2.0"


def test_app_updater_no_deadlock_stale_reset_cancel_and_toctou_lock(tmp_path: Path, monkeypatch):
    import app_updater

    fake_exe_bytes = b"MZ-FAKE-INNO-INSTALLER-PAYLOAD" * 1024
    good_sha = hashlib.sha256(fake_exe_bytes).hexdigest()
    bad_sha = "0" * 64

    cfg = {"version": "3.1.0", "github_owner": "sshuaichai", "github_repo": "3D-MedSeg-Hub", "mirror_prefix": ""}
    upd = app_updater.AppUpdater(tmp_path, tmp_path, cfg)

    class _FakeResp(io.BytesIO):
        def __init__(self, data: bytes):
            super().__init__(data)
            self.headers = {"Content-Length": str(len(data))}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()

    def _mk_rel(ver: str) -> bytes:
        return json.dumps([
            {
                "tag_name": f"v{ver}",
                "draft": False,
                "prerelease": False,
                "html_url": f"https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/v{ver}",
                "assets": [
                    {"name": f"3D-MedSeg-Hub-Setup-v{ver}-Win64.exe", "size": len(fake_exe_bytes), "browser_download_url": f"https://github.com/sshuaichai/3D-MedSeg-Hub/releases/download/v{ver}/3D-MedSeg-Hub-Setup-v{ver}-Win64.exe"},
                    {"name": f"3D-MedSeg-Hub-Setup-v{ver}-Win64.exe.sha256", "size": 100, "browser_download_url": f"https://github.com/sshuaichai/3D-MedSeg-Hub/releases/download/v{ver}/3D-MedSeg-Hub-Setup-v{ver}-Win64.exe.sha256"},
                ],
            }
        ]).encode()

    # 1. Cooldown check MUST NOT deadlock!
    monkeypatch.setattr(app_updater, "_open_https", lambda url, **kw: _FakeResp(_mk_rel("3.2.0")))
    st1 = upd.check_for_updates(force=True)
    assert st1["has_update"] is True and st1["latest_version"] == "3.2.0"
    st2 = upd.check_for_updates(force=False)  # hits cooldown branch under lock — must return immediately!
    assert st2["latest_version"] == "3.2.0"

    # 2. SHA-256 mismatch MUST fail and delete .part
    monkeypatch.setattr(
        app_updater,
        "_open_https",
        lambda url, **kw: _FakeResp(f"{bad_sha}  3D-MedSeg-Hub-Setup-v3.2.0-Win64.exe\n".encode()) if url.endswith(".sha256") else _FakeResp(fake_exe_bytes),
    )
    upd.start_download()
    upd._dl_thread.join(timeout=5.0)
    assert upd.get_status()["download_state"] == "error"
    assert not (upd.updates_dir / "3D-MedSeg-Hub-Setup-v3.2.0-Win64.exe.part").exists()

    # 3. Valid SHA-256 succeeds and promotes atomically
    monkeypatch.setattr(
        app_updater,
        "_open_https",
        lambda url, **kw: _FakeResp(f"{good_sha}  3D-MedSeg-Hub-Setup-v3.2.0-Win64.exe\n".encode()) if url.endswith(".sha256") else _FakeResp(fake_exe_bytes),
    )
    upd.start_download()
    upd._dl_thread.join(timeout=5.0)
    st_ok = upd.get_status()
    assert st_ok["download_state"] == "ready"
    assert st_ok["ready_version"] == "3.2.0"
    assert st_ok["can_auto_apply"] is True

    # 4. Refreshing to a newer release v3.3.0 MUST invalidate stale v3.2.0 ready installer!
    monkeypatch.setattr(app_updater, "_open_https", lambda url, **kw: _FakeResp(_mk_rel("3.3.0")))
    st_new = upd.check_for_updates(force=True)
    assert st_new["latest_version"] == "3.3.0"
    assert st_new["download_state"] == "idle"
    assert st_new["can_auto_apply"] is False

    # 5. Re-download v3.3.0, test Win32 non-write-share lock prevents concurrent local tampering, and verify concurrent apply_update blocks!
    monkeypatch.setattr(
        app_updater,
        "_open_https",
        lambda url, **kw: _FakeResp(f"{good_sha}  3D-MedSeg-Hub-Setup-v3.3.0-Win64.exe\n".encode()) if url.endswith(".sha256") else _FakeResp(fake_exe_bytes),
    )
    upd.start_download()
    upd._dl_thread.join(timeout=5.0)
    st33 = upd.get_status()
    assert st33["download_state"] == "ready"

    cached_exe = Path(st33["ready_installer_path"])
    if os.name == "nt":
        h = app_updater._acquire_win32_read_only_lock(cached_exe)
        try:
            with pytest.raises(PermissionError):
                with open(cached_exe, "ab") as f:
                    f.write(b"tamper")
        finally:
            app_updater._release_win32_handle(h)

    # 6. Concurrent apply_update rejection when state is `applying` or `checking`
    with upd._lock:
        upd._state["check_state"] = "checking"
    with pytest.raises(RuntimeError, match="正在检查最新版本"):
        upd.apply_update()
    with upd._lock:
        upd._state["check_state"] = "checked"
        upd._state["download_state"] = "applying"
    with pytest.raises(RuntimeError, match="已在启动中"):
        upd.apply_update()
    with upd._lock:
        upd._state["download_state"] = "ready"

    # 6b. Cancellation during cached verification MUST end in `cancelled` (never `ready`)
    upd._cancel_event.set()
    with pytest.raises(InterruptedError):
        app_updater.sha256_file(cached_exe, cancel_event=upd._cancel_event)
    upd._cancel_event.clear()

    # 7. TOCTOU tampering on disk before apply_update is caught and blocked
    cached_exe.write_bytes(b"TAMPERED-BYTES")
    with pytest.raises(RuntimeError, match="二次 SHA-256 校验失败"):
        upd.apply_update()


def test_local_server_upgrade_admission_lock_and_ui_wiring():
    from local_server import LocalWorkstationServer

    srv = LocalWorkstationServer(PROJECT_ROOT)
    base_url = srv.start().rstrip("/")
    try:
        with urllib.request.urlopen(f"{base_url}/api/app-update/status", timeout=10) as r:
            assert r.status == 200
            data = json.loads(r.read().decode("utf-8"))
        assert data["ok"] is True
        assert data["update"]["current_version"] == "3.1.0"

        # When upgrade_in_progress is True, starting segmentation or model download MUST be rejected with 409!
        with srv.state.lock:
            srv.state.upgrade_in_progress = True
        try:
            for endpoint in ("/api/segment/start", "/api/models/download-all"):
                req = urllib.request.Request(
                    f"{base_url}{endpoint}",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with pytest.raises(urllib.error.HTTPError) as exc:
                    urllib.request.urlopen(req, timeout=10)
                assert exc.value.code == 409
        finally:
            with srv.state.lock:
                srv.state.upgrade_in_progress = False
    finally:
        srv.stop()

    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    app_js = (PROJECT_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")
    for elem in ("btn-app-update-pill", "app-update-modal", "settings-update-card", "btn-upd-check", "btn-upd-apply"):
        assert elem in html
    assert "checkAppUpdates(" in app_js and "quitForUpdate(" in app_js
