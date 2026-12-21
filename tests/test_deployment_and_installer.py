"""Clean-PC deployment, writable data-root isolation, atomic weight download, and repo hygiene tests."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import sys
import threading
import zipfile
from functools import partial
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app_paths import resolve_config_paths, resolve_data_root
from engines.nnunet_generic_engine import GenericNNUNetEngine
from weight_manager import WeightManager


def test_resolve_data_root_redirects_program_files(tmp_path, monkeypatch):
    """Program Files installations MUST deterministically use per-user LOCALAPPDATA regardless of elevation."""
    fake_pf = tmp_path / "Program Files"
    fake_app = fake_pf / "3D-MedSeg-Hub"
    fake_app.mkdir(parents=True)
    fake_local = tmp_path / "LocalAppData"
    fake_local.mkdir()

    monkeypatch.delenv("MEDSEG_DATA_DIR", raising=False)
    monkeypatch.setenv("ProgramFiles", str(fake_pf))
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local))

    data_root = resolve_data_root(fake_app)
    assert data_root == (fake_local / "3D-MedSeg-Hub").resolve()

    # Writable custom directory (e.g. D:\3D-MedSeg-Hub) remains portable in-place
    portable = tmp_path / "CustomInstall" / "3D-MedSeg-Hub"
    portable.mkdir(parents=True)
    assert resolve_data_root(portable) == portable.resolve()

    # Config read falls back to bundled config, while write always targets data_root
    (fake_app / "config").mkdir(parents=True)
    (fake_app / "config" / "app_config.json").write_text('{"version":"3.0.0"}', encoding="utf-8")
    r_cfg, w_cfg = resolve_config_paths(fake_app, data_root)
    assert r_cfg == (fake_app / "config" / "app_config.json").resolve()
    assert w_cfg == (data_root / "config" / "app_config.json").resolve()


def test_atomic_weight_download_verify_and_install(tmp_path):
    """Simulate a fresh Windows PC auto-downloading a .segpkg.zip from GitHub Releases."""
    # 1. Create a realistic nnU-Net v2 .segpkg.zip in a local HTTP server dir
    srv_dir = tmp_path / "http_srv"
    srv_dir.mkdir()
    pkg_zip = srv_dir / "Dataset999_Test.segpkg.zip"
    with zipfile.ZipFile(pkg_zip, "w") as zf:
        zf.writestr("segpkg_manifest.json", json.dumps({"model_id": "test_nn", "engine": "custom_nnunet"}))
        zf.writestr("Dataset999_Test/LICENSE.txt", "MIT License")
        zf.writestr("Dataset999_Test/nnUNetTrainer__nnUNetPlans__3d_fullres/dataset.json", '{"labels":{"background":0,"lesion":1}}')
        zf.writestr("Dataset999_Test/nnUNetTrainer__nnUNetPlans__3d_fullres/plans.json", "{}")
        zf.writestr("Dataset999_Test/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth", b"PTH" * 1024)
    good_sha = hashlib.sha256(pkg_zip.read_bytes()).hexdigest()

    # Also test raw .onnx download never gets saved as .segpkg.zip
    onnx_file = srv_dir / "segmenter.onnx"
    onnx_file.write_bytes(b"ONNX" * 512)

    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(srv_dir))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    try:
        proj = tmp_path / "app"
        data_root = tmp_path / "user_data"
        (proj / "registry").mkdir(parents=True)
        models_json = {
            "schema_version": "2.0",
            "updated_at": "2026-12-21",
            "hub_name": "3D MedSeg Hub",
            "models": [
                {
                    "id": "test_nn",
                    "name": "Test nnU-Net",
                    "engine": "custom_nnunet",
                    "subproject": "nnunet_v2",
                    "task": "999",
                    "modality": "CT",
                    "version": "1.0",
                    "download_mode": "direct_zip",
                    "download_url": f"http://127.0.0.1:{port}/Dataset999_Test.segpkg.zip",
                    "sha256": good_sha,
                    "local_subdir": "custom_nnunet",
                    "expected_folder": "Dataset999_Test",
                    "expected_folders": ["Dataset999_Test"],
                },
                {
                    "id": "test_nn_bad_sha",
                    "name": "Bad SHA",
                    "engine": "custom_nnunet",
                    "subproject": "nnunet_v2",
                    "task": "998",
                    "modality": "CT",
                    "version": "1.0",
                    "download_mode": "direct_zip",
                    "download_url": f"http://127.0.0.1:{port}/Dataset999_Test.segpkg.zip",
                    "sha256": "0" * 64,
                    "local_subdir": "custom_nnunet",
                    "expected_folder": "Dataset998_Bad",
                    "expected_folders": ["Dataset998_Bad"],
                },
                {
                    "id": "test_onnx_ext",
                    "name": "Test ONNX",
                    "engine": "custom_nnunet",
                    "subproject": "ultrasound",
                    "task": "us_test",
                    "modality": "US",
                    "version": "1.0",
                    "download_mode": "direct_onnx",
                    "download_url": f"http://127.0.0.1:{port}/segmenter.onnx",
                    "release_asset": "WRONG_NAME.segpkg.zip",
                    "local_subdir": "ultrasound",
                    "expected_folder": "busi_test",
                },
            ],
        }
        (proj / "registry" / "models.json").write_text(json.dumps(models_json), encoding="utf-8")
        cfg = {
            "execution_mode": "local_subprocess",
            "paths": {"weights_root": "./weights", "offline_packages_root": "./offline_packages"},
        }
        eng = GenericNNUNetEngine(data_root / "weights" / "custom_nnunet", project_root=proj)
        wm = WeightManager(proj, cfg, {"custom_nnunet": eng}, data_root=data_root)

        # Good download promotes atomically, strips manifest, and passes check_model_installed
        assert not eng.check_model_installed(models_json["models"][0])
        wm.download_model("test_nn")
        assert eng.check_model_installed(models_json["models"][0])
        assert not (data_root / "weights" / "custom_nnunet" / "segpkg_manifest.json").exists()
        assert (data_root / "weights" / "custom_nnunet" / "Dataset999_Test" / "LICENSE.txt").is_file()

        # Bad SHA must fail BEFORE extraction and leave nothing installed
        with pytest.raises(Exception):
            wm.download_model("test_nn_bad_sha")
        assert not (data_root / "weights" / "custom_nnunet" / "Dataset998_Bad").exists()

        # Raw .onnx must save as segmenter.onnx, NEVER as WRONG_NAME.segpkg.zip
        dst_onnx = wm.download_model("test_onnx_ext")
        assert dst_onnx.name == "segmenter.onnx" and dst_onnx.is_file()
    finally:
        httpd.shutdown()


def test_automatic_backup_mirror_fallback(tmp_path):
    """When primary upstream fails (e.g., 404/network error), WeightManager must auto-fallback to backup_download_url."""
    srv_dir = tmp_path / "http_srv"
    srv_dir.mkdir()
    bak_zip = srv_dir / "us_busi_breast_backup_v1.0.segpkg.zip"
    with zipfile.ZipFile(bak_zip, "w") as zf:
        zf.writestr(
            "segpkg_manifest.json",
            json.dumps({
                "model_id": "test_backup_us",
                "engine": "custom_nnunet",
                "local_subdir": "ultrasound",
                "expected_folder": "busi_backup_test",
            }),
        )
        zf.writestr("LICENSE.txt", "MIT License")
        zf.writestr("busi_backup_test/segmenter.onnx", b"ONNX_BACKUP" * 512)
    bak_sha = hashlib.sha256(bak_zip.read_bytes()).hexdigest()

    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(srv_dir))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    try:
        proj = tmp_path / "app"
        data_root = tmp_path / "user_data"
        (proj / "registry").mkdir(parents=True)
        models_json = {
            "schema_version": "2.0",
            "updated_at": "2026-12-21",
            "hub_name": "3D MedSeg Hub",
            "models": [
                {
                    "id": "test_backup_us",
                    "name": "Test Backup Fallback",
                    "engine": "custom_nnunet",
                    "subproject": "ultrasound",
                    "task": "us_backup",
                    "modality": "US",
                    "version": "1.0",
                    "download_mode": "direct_onnx",
                    "download_url": f"http://127.0.0.1:{port}/MISSING_PRIMARY_404.onnx",
                    "backup_download_url": f"http://127.0.0.1:{port}/us_busi_breast_backup_v1.0.segpkg.zip",
                    "backup_sha256": bak_sha,
                    "local_subdir": "ultrasound",
                    "expected_folder": "busi_backup_test",
                }
            ],
        }
        (proj / "registry" / "models.json").write_text(json.dumps(models_json), encoding="utf-8")
        cfg = {
            "execution_mode": "local_subprocess",
            "paths": {"weights_root": "./weights", "offline_packages_root": "./offline_packages"},
        }
        eng = GenericNNUNetEngine(data_root / "weights" / "custom_nnunet", project_root=proj)
        wm = WeightManager(proj, cfg, {"custom_nnunet": eng}, data_root=data_root)

        msgs = []
        wm.download_model("test_backup_us", progress_cb=lambda p, m: msgs.append(m))

        installed_file = data_root / "weights" / "ultrasound" / "busi_backup_test" / "segmenter.onnx"
        assert installed_file.is_file()
        assert not (data_root / "weights" / "ultrasound" / "segpkg_manifest.json").exists()
        assert any("备份镜像" in m for m in msgs)

        # Malformed archive without any real weight file (or zero-byte / __MACOSX only) must be rejected & preserve install
        bad_zip = srv_dir / "empty_bad.segpkg.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("busi_backup_test/segmenter.onnx", b"")  # zero-byte weight must fail
            zf.writestr("__MACOSX/busi_backup_test/fake.onnx", b"MACOS_JUNK" * 64)
        models_json["models"][0]["backup_download_url"] = f"http://127.0.0.1:{port}/empty_bad.segpkg.zip"
        models_json["models"][0]["backup_sha256"] = hashlib.sha256(bad_zip.read_bytes()).hexdigest()
        (proj / "registry" / "models.json").write_text(json.dumps(models_json), encoding="utf-8")
        with pytest.raises(ValueError, match="未检测到有效非空模型权重文件"):
            wm.download_model("test_backup_us")
        assert installed_file.is_file() and installed_file.read_bytes() == b"ONNX_BACKUP" * 512

        # Missing mandatory backup_sha256 for weights-backup-v1.0 mirror must fail before download
        models_json["models"][0]["backup_download_url"] = (
            f"http://127.0.0.1:{port}/weights-backup-v1.0/us_busi_breast_backup_v1.0.segpkg.zip"
        )
        models_json["models"][0]["backup_sha256"] = ""
        (proj / "registry" / "models.json").write_text(json.dumps(models_json), encoding="utf-8")
        with pytest.raises(ValueError, match="backup_sha256"):
            wm.download_model("test_backup_us")
        assert installed_file.is_file()

        # Mid-promotion failure creating a partial destination must clean up and restore backup intact
        import shutil as _shutil
        models_json["models"][0]["backup_download_url"] = f"http://127.0.0.1:{port}/us_busi_breast_backup_v1.0.segpkg.zip"
        models_json["models"][0]["backup_sha256"] = bak_sha
        (proj / "registry" / "models.json").write_text(json.dumps(models_json), encoding="utf-8")
        real_move = _shutil.move
        move_calls = {"n": 0}

        def flaky_move(src, dst):
            move_calls["n"] += 1
            if move_calls["n"] == 2:
                Path(dst).mkdir(parents=True, exist_ok=True)
                (Path(dst) / "partial_corrupt.tmp").write_bytes(b"BROKEN")
                raise OSError("Simulated mid-promotion I/O failure")
            return real_move(src, dst)

        monkeypatch_orig = _shutil.move
        _shutil.move = flaky_move
        try:
            with pytest.raises(OSError, match="Simulated mid-promotion"):
                wm.download_model("test_backup_us")
        finally:
            _shutil.move = monkeypatch_orig
        assert installed_file.is_file() and installed_file.read_bytes() == b"ONNX_BACKUP" * 512
        assert not (installed_file.parent / "partial_corrupt.tmp").exists()
    finally:
        httpd.shutdown()


def test_repo_sanitized_no_personal_paths():
    """Ensure no hardcoded local personal paths remain in tracked source or config."""
    forbidden = ("D:\\zhuomian\\", "E:\\Task002\\", "C:\\Users\\sshua\\")
    scan_dirs = [PROJECT_ROOT / "app", PROJECT_ROOT / "backend", PROJECT_ROOT / "frontend" / "js", PROJECT_ROOT / "config", PROJECT_ROOT / "scripts"]
    hits = []
    for d in scan_dirs:
        if not d.exists():
            continue
        for fp in d.rglob("*"):
            if not fp.is_file() or fp.suffix.lower() not in (".py", ".js", ".json", ".html", ".css"):
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for tok in forbidden:
                if tok.lower() in txt.lower():
                    hits.append(f"{fp.relative_to(PROJECT_ROOT)} contains {tok!r}")
    assert not hits, f"Leaked personal local paths: {hits}"

    # Also verify app_config.json has github_owner & github_repo configured
    cfg = json.loads((PROJECT_ROOT / "config" / "app_config.json").read_text(encoding="utf-8"))
    assert cfg["github_owner"] == "sshuaichai"
    assert cfg["github_repo"] == "3D-MedSeg-Hub"
