from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from batch_io import organize_batch_labels, scan_medical_folder, should_skip_existing_case


def _make_nifti_with_dirty_header(path: Path, arr: np.ndarray, affine: np.ndarray | None = None) -> Path:
    aff = affine if affine is not None else np.diag([1.0, 1.0, 1.0, 1.0])
    hdr = nib.Nifti1Header()
    hdr.set_data_shape(arr.shape)
    hdr.set_data_dtype(arr.dtype)
    hdr.set_zooms((1.0, 1.0, 1.0))
    hdr["descrip"] = b"PHI_PATIENT_NAME_SECRET"
    hdr["aux_file"] = b"HOSPITAL_ID_12345"
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(arr, aff, header=hdr), str(path))
    return path


def _assert_clean_header(nifti_path: Path) -> None:
    nii = nib.load(str(nifti_path))
    for field in ("descrip", "aux_file", "db_name", "intent_name"):
        assert nii.header[field].tobytes().strip(b"\x00") == b"", f"Header field {field} not clean in {nifti_path}"
    assert len(nii.header.extensions) == 0


def test_scan_medical_folder_groups_dicom_and_discovers_volumes_and_us(tmp_path: Path):
    root = tmp_path / "cohort"

    # Nested DICOM series with multiple slices (.dcm and .DCM) -> MUST be grouped as 1 case
    dcm_dir = root / "study_a" / "ct_series_01"
    dcm_dir.mkdir(parents=True)
    (dcm_dir / "slice_001.dcm").write_bytes(b"\x00" * 1024)
    (dcm_dir / "slice_002.dcm").write_bytes(b"\x00" * 1024)
    (dcm_dir / "slice_003.DCM").write_bytes(b"\x00" * 1024)

    # 3D NIfTI volumes (CT & MR)
    vol_ct = root / "volumes" / "subj01_ct.nii.gz"
    vol_mr = root / "volumes" / "subj02_t2_mri.nii.gz"
    _make_nifti_with_dirty_header(vol_ct, np.zeros((4, 4, 4), dtype=np.uint8))
    _make_nifti_with_dirty_header(vol_mr, np.zeros((4, 4, 4), dtype=np.uint8))

    # 2D ultrasound PNG
    us_png = root / "ultrasound" / "thyroid_01.png"
    us_png.parent.mkdir(parents=True)
    us_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 128)

    items = scan_medical_folder(root)
    assert len(items) == 4, f"Expected 4 grouped cases, got {len(items)}: {items}"

    # Deterministic on repeated calls
    assert items == scan_medical_folder(root)

    # Required keys and unique IDs
    required_keys = {"id", "name", "path", "kind", "modality_hint", "size_mb"}
    ids = set()
    for it in items:
        assert required_keys.issubset(it.keys())
        assert it["id"] not in ids
        ids.add(it["id"])
        assert isinstance(it["size_mb"], float)

    by_kind = {}
    for it in items:
        by_kind.setdefault(it["kind"], []).append(it)

    assert len(by_kind["dicom_dir"]) == 1
    assert Path(by_kind["dicom_dir"][0]["path"]) == dcm_dir.resolve()
    assert by_kind["dicom_dir"][0]["modality_hint"] == "CT"
    assert not any(it["path"].lower().endswith(".dcm") for it in items)

    assert len(by_kind["volume"]) == 2
    vol_mods = {Path(it["path"]).name: it["modality_hint"] for it in by_kind["volume"]}
    assert vol_mods["subj01_ct.nii.gz"] == "CT"
    assert vol_mods["subj02_t2_mri.nii.gz"] == "MR"

    assert len(by_kind["image_2d"]) == 1
    assert by_kind["image_2d"][0]["modality_hint"] == "US"


def test_organize_batch_labels_both_per_case_and_by_class_zero_overwrite(tmp_path: Path):
    src_dir = tmp_path / "preds"
    out_dir = tmp_path / "organized"

    # Case 001: liver (50 voxels) + spleen (20 voxels)
    m1 = np.zeros((16, 16, 16), dtype=np.uint8)
    m1[0:5, 0:5, 0:2] = 1  # 50
    m1[8:10, 8:10, 0:5] = 2  # 20
    p1 = _make_nifti_with_dirty_header(src_dir / "case_001.nii.gz", m1)

    # Case 002: liver (75 voxels) + tumor (12 voxels)
    m2 = np.zeros((16, 16, 16), dtype=np.uint8)
    m2[1:6, 1:6, 1:4] = 1  # 75
    m2[10:12, 10:12, 1:4] = 3  # 12
    p2 = _make_nifti_with_dirty_header(src_dir / "case_002.nii.gz", m2)

    label_map = {
        1: {"key": "liver", "en": "liver", "zh": "肝脏"},
        2: {"key": "spleen", "en": "spleen", "zh": "脾脏"},
        3: {"key": "liver_tumor", "en": "liver tumor", "zh": "肝肿瘤"},
    }

    manifest = organize_batch_labels(
        [
            {"case_id": "case_001", "task_tag": "ts_total", "mask_path": p1, "label_map": label_map},
            {"case_id": "case_002", "task_tag": "ts_total", "mask_path": p2, "label_map": label_map},
        ],
        out_dir=out_dir,
        organization="both",
        naming_style="monai",
        deidentify=True,
    )

    # Verify per_case layout
    c1_liver = out_dir / "per_case" / "case_001" / "ts_total" / "case_001_liver_label.nii.gz"
    c1_spleen = out_dir / "per_case" / "case_001" / "ts_total" / "case_001_spleen_label.nii.gz"
    c1_trans = out_dir / "per_case" / "case_001" / "ts_total" / "case_001_trans.nii.gz"
    c2_liver = out_dir / "per_case" / "case_002" / "ts_total" / "case_002_liver_label.nii.gz"
    c2_tumor = out_dir / "per_case" / "case_002" / "ts_total" / "case_002_liver_tumor_label.nii.gz"
    c2_trans = out_dir / "per_case" / "case_002" / "ts_total" / "case_002_trans.nii.gz"

    for f in (c1_liver, c1_spleen, c1_trans, c2_liver, c2_tumor, c2_trans):
        assert f.is_file(), f"Missing per_case output: {f}"
        _assert_clean_header(f)

    # Verify by_class/liver/ contains BOTH cases with exact zero-overwrite voxel counts
    bc_c1_liver = out_dir / "by_class" / "liver" / "case_001_liver_label.nii.gz"
    bc_c2_liver = out_dir / "by_class" / "liver" / "case_002_liver_label.nii.gz"
    bc_c1_spleen = out_dir / "by_class" / "spleen" / "case_001_spleen_label.nii.gz"
    bc_c2_tumor = out_dir / "by_class" / "liver_tumor" / "case_002_liver_tumor_label.nii.gz"

    for f in (bc_c1_liver, bc_c2_liver, bc_c1_spleen, bc_c2_tumor):
        assert f.is_file(), f"Missing by_class output: {f}"
        _assert_clean_header(f)

    assert int(np.count_nonzero(nib.load(str(bc_c1_liver)).get_fdata())) == 50
    assert int(np.count_nonzero(nib.load(str(bc_c2_liver)).get_fdata())) == 75
    assert int(np.count_nonzero(nib.load(str(bc_c1_spleen)).get_fdata())) == 20
    assert int(np.count_nonzero(nib.load(str(bc_c2_tumor)).get_fdata())) == 12

    # Verify MONAI-compatible batch_label_manifest.json
    manifest_file = out_dir / "batch_label_manifest.json"
    assert manifest_file.is_file()
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert loaded["organization"] == "both"
    assert loaded["case_count"] == 2
    assert loaded["labels"] == {"0": "background", "1": "liver", "2": "spleen", "3": "liver_tumor"}
    assert loaded["by_class"]["liver"]["count"] == 2
    assert manifest["manifest_path"] == str(manifest_file.resolve())


def test_should_skip_existing_case_before_and_after_export(tmp_path: Path):
    out_dir = tmp_path / "batch_out"
    assert should_skip_existing_case(out_dir, "case_001", "ts_total", naming_style="monai") is False

    m = np.zeros((10, 10, 10), dtype=np.uint8)
    m[2:5, 2:5, 2:5] = 1
    mp = _make_nifti_with_dirty_header(tmp_path / "c1.nii.gz", m)

    organize_batch_labels(
        [
            {
                "case_id": "case_001",
                "task_tag": "ts_total",
                "mask_path": mp,
                "label_map": {1: {"key": "liver", "en": "liver", "zh": "肝脏"}},
            }
        ],
        out_dir=out_dir,
        organization="both",
        naming_style="monai",
        deidentify=True,
    )

    assert should_skip_existing_case(out_dir, "case_001", "ts_total", naming_style="monai") is True
    assert should_skip_existing_case(out_dir, "case_001", "other_task", naming_style="monai") is False
    assert should_skip_existing_case(out_dir, "case_002", "ts_total", naming_style="monai") is False


def test_scan_skips_labels_and_output_dirs(tmp_path: Path):
    root = tmp_path / "nnunet_dataset"
    _make_nifti_with_dirty_header(root / "imagesTr" / "case01_0000.nii.gz", np.zeros((4, 4, 4), dtype=np.uint8))
    _make_nifti_with_dirty_header(root / "labelsTr" / "case01.nii.gz", np.zeros((4, 4, 4), dtype=np.uint8))
    _make_nifti_with_dirty_header(root / "labelsTs" / "case02.nii.gz", np.zeros((4, 4, 4), dtype=np.uint8))
    _make_nifti_with_dirty_header(root / "outputs" / "seg.nii.gz", np.zeros((4, 4, 4), dtype=np.uint8))
    _make_nifti_with_dirty_header(root / "_raw_tmp" / "tmp.nii.gz", np.zeros((4, 4, 4), dtype=np.uint8))

    items = scan_medical_folder(root)
    assert len(items) == 1
    assert items[0]["name"] == "case01_0000.nii.gz"


def test_preflight_fallback_and_strict_docker_abort(tmp_path: Path):
    from unittest.mock import patch
    import pytest
    from worker_runner import FatalRuntimeError, preflight_engine_runtime

    fake_cfg_default = {"execution_mode": "docker", "docker": {"fallback_to_local_gpu": True}}
    fake_cfg_strict = {"execution_mode": "docker_strict", "docker": {"fallback_to_local_gpu": False}}

    with patch("docker_runner.find_docker_binary", return_value=None):
        with patch("worker_runner._can_use_local_runtime", return_value=(True, {"executable": sys.executable, "env_name": "nnuv2", "cuda_available": True})):
            mode, lbl = preflight_engine_runtime(PROJECT_ROOT, fake_cfg_default, "monai")
            assert mode == "local_fallback"
            assert "nnuv2" in lbl

            with pytest.raises(FatalRuntimeError):
                preflight_engine_runtime(PROJECT_ROOT, fake_cfg_strict, "monai")

        with patch("worker_runner._can_use_local_runtime", return_value=(False, {"warning": "missing monai"})):
            with pytest.raises(FatalRuntimeError, match="Docker Desktop"):
                preflight_engine_runtime(PROJECT_ROOT, fake_cfg_default, "monai")


def test_unified_left_rail_no_duplicate_batch_button():
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    for legacy_id in ('id="btn-run-batch"', 'id="btn-cancel-batch"', 'id="sel-batch-org"', 'id="batch-progress"', 'id="batch-msg"'):
        assert legacy_id not in html, f"Duplicate Step 1 batch control should be removed: {legacy_id}"
    for unified_id in ('id="btn-run-seg"', 'id="btn-run-seg-text"', 'id="step3-mode-hint"', 'id="btn-open-batch-out"'):
        assert unified_id in html, f"Missing unified Step 3 control: {unified_id}"


def test_batch_http_continues_past_corrupt_cases_and_handles_409_and_fatal_abort(tmp_path: Path):
    import time
    import urllib.error
    import urllib.request
    from unittest.mock import patch

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from local_server import LocalWorkstationServer
    from worker_runner import FatalRuntimeError

    # 3 corrupt NIfTIs followed by 1 valid NIfTI -> MUST continue to the 4th valid case!
    in_dir = tmp_path / "mixed_cases"
    in_dir.mkdir()
    for i in range(1, 4):
        (in_dir / f"bad_{i}.nii.gz").write_bytes(b"corrupt_not_gzip")
    good_vol = _make_nifti_with_dirty_header(in_dir / "good_04.nii.gz", np.ones((8, 8, 8), dtype=np.float32))

    # Fake prediction mask written by mocked engine
    fake_mask_src = tmp_path / "fake_pred.nii.gz"
    m_arr = np.zeros((8, 8, 8), dtype=np.uint8)
    m_arr[2:5, 2:5, 2:5] = 1
    _make_nifti_with_dirty_header(fake_mask_src, m_arr)

    srv = LocalWorkstationServer(PROJECT_ROOT)
    base_url = srv.start().rstrip("/")
    sess_file = PROJECT_ROOT / "cache" / "last_session.json"
    sess_backup = sess_file.read_bytes() if sess_file.is_file() else None

    def _post(path: str, body: dict):
        req = urllib.request.Request(
            base_url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    def _get(path: str):
        with urllib.request.urlopen(base_url + path, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        out_ok = tmp_path / "out_mixed"
        cases = [
            {"id": f"bad_{i}", "name": f"bad_{i}.nii.gz", "path": str(in_dir / f"bad_{i}.nii.gz"), "kind": "volume"}
            for i in range(1, 4)
        ] + [{"id": "good_04", "name": "good_04.nii.gz", "path": str(good_vol), "kind": "volume"}]

        def _fake_exec(**kwargs):
            out_p = Path(kwargs["payload"]["output_dir"]) / "segmentation_multilabel.nii.gz"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(fake_mask_src.read_bytes())
            return ({"primary_mask_path": str(out_p), "label_map": {"1": {"key": "liver", "en": "liver", "zh": "肝脏"}}}, "local:mock")

        with patch("local_server.preflight_engine_runtime", return_value=("local_fallback", "local:mock")):
            with patch("local_server.execute_engine_job", side_effect=_fake_exec):
                _post("/api/batch/start", {
                    "cases": cases,
                    "models": [{"id": "ts_liver_segments", "engine": "totalsegmentator", "task": "liver_segments", "params": {}}],
                    "organization": "by_class",
                    "output_dir": str(out_ok),
                    "existing_policy": "overwrite",
                    "auto_download": False,
                })
                for _ in range(40):
                    b = _get("/api/batch/status")["batch"]
                    if b.get("state") in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.1)
                assert b["state"] == "completed", f"Expected completed with 1 valid case after 3 corrupt ones: {b}"
                assert b["succeeded"] == 1
                assert b["failed"] == 3
                assert b["unprocessed"] == 0
                assert Path(b["errors_report_path"]).is_file()

        # Systemic FatalRuntimeError in preflight -> immediate failed state with unprocessed == 4
        out_fatal = tmp_path / "out_fatal"
        with patch("local_server.preflight_engine_runtime", side_effect=FatalRuntimeError("Docker Desktop 未启动")):
            _post("/api/batch/start", {
                "cases": cases,
                "models": [{"id": "ts_liver_segments", "engine": "totalsegmentator", "task": "liver_segments", "params": {}}],
                "organization": "by_class",
                "output_dir": str(out_fatal),
                "auto_download": False,
            })
            for _ in range(40):
                b2 = _get("/api/batch/status")["batch"]
                if b2.get("state") in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.1)
            assert b2["state"] == "failed"
            assert b2["unprocessed"] == 4
            assert "Docker Desktop" in b2["message"]

        # Overlapping batch start -> HTTP 409
        srv.state.set_status("batch_status", {"state": "running"})
        try:
            _post("/api/batch/start", {
                "cases": cases,
                "models": [{"id": "ts_liver_segments", "engine": "totalsegmentator", "task": "liver_segments", "params": {}}],
            })
            assert False, "Expected HTTP 409 for overlapping batch start"
        except urllib.error.HTTPError as he:
            assert he.code == 409
        finally:
            srv.state.set_status("batch_status", {"state": "idle"})
    finally:
        srv.stop()


def test_monai_mask_validation_rejects_wraparound_and_fractional():
    import pytest
    from engines.monai_engine import _validate_and_cast_integer_mask

    # Valid uint8 and uint16 discrete masks
    ok8 = _validate_and_cast_integer_mask(np.array([0.0, 1.0, 132.0], dtype=np.float32), "brain")
    assert ok8.dtype == np.uint8 and ok8.tolist() == [0, 1, 132]
    ok16 = _validate_and_cast_integer_mask(np.array([0.0, 300.0, 65535.0], dtype=np.float64), "brain")
    assert ok16.dtype == np.uint16 and ok16.tolist() == [0, 300, 65535]

    # Must reject 65535.5 (would wrap to 0 in uint16!), 60000.25 (detects default rtol), large fractional, negative, NaN
    for bad in (
        np.array([0.0, 65535.5], dtype=np.float64),
        np.array([0.0, 60000.25], dtype=np.float64),
        np.array([0.0, 10000.25], dtype=np.float64),
        np.array([-1.0, 2.0], dtype=np.float32),
        np.array([0.0, np.nan], dtype=np.float32),
        np.array([65536.0], dtype=np.float64),
    ):
        with pytest.raises(RuntimeError):
            _validate_and_cast_integer_mask(bad, "brain")


def test_runtime_manager_never_probes_frozen_gui_exe():
    from runtime_manager import _is_valid_python_interpreter, probe_python_runtime

    fake_gui_exe = Path(r"D:\zhuomian\SegTool\3D_MedSeg_Hub.exe")
    assert _is_valid_python_interpreter(fake_gui_exe) is False
    res = probe_python_runtime(fake_gui_exe)
    assert res["ok"] is False
    assert "Skipped" in res["error"]


def test_nnunet_case_id_derivation_and_label_naming(tmp_path: Path):
    from label_composer import compose_multi_task_outputs, derive_nnunet_case_id

    # Exact user example: BraTS_GLI_1_image_0000 -> BraTS_GLI_1_image (preserving case, stripping _0000!)
    assert derive_nnunet_case_id("BraTS_GLI_1_image_0000.nii.gz") == "BraTS_GLI_1_image"
    # Secondary channel _0001 stays distinct so scan order never causes misattribution
    assert derive_nnunet_case_id("BraTS_GLI_1_image_0001.nii.gz") == "BraTS_GLI_1_image_0001"
    assert derive_nnunet_case_id("AMOS_0126_0000.nii.gz") == "AMOS_0126"
    # Windows reserved device names & dot traversal safely escaped
    assert derive_nnunet_case_id("CON_0000.nii.gz") == "case_CON"
    assert derive_nnunet_case_id("NUL.nii.gz") == "case_NUL"
    assert derive_nnunet_case_id("..").startswith("case")
    # Non-channel numeric suffixes MUST NOT be stripped!
    assert derive_nnunet_case_id("kits23_case_00001.nii.gz") == "kits23_case_00001"
    assert derive_nnunet_case_id("CT_2024.nii.gz") == "CT_2024"
    assert derive_nnunet_case_id("case_001.nii.gz") == "case_001"

    # Folder scan with single-channel *_0000 and multi-channel _0000.._0002
    folder = tmp_path / "nnunet_images"
    _make_nifti_with_dirty_header(folder / "BraTS_GLI_1_image_0000.nii.gz", np.zeros((4, 4, 4), dtype=np.uint8))
    _make_nifti_with_dirty_header(folder / "BraTS_GLI_2_image_0000.nii.gz", np.zeros((4, 4, 4), dtype=np.uint8))
    _make_nifti_with_dirty_header(folder / "BraTS_GLI_2_image_0001.nii.gz", np.zeros((4, 4, 4), dtype=np.uint8))
    scanned = scan_medical_folder(folder)
    ids = [c["id"] for c in scanned]
    assert ids == ["BraTS_GLI_1_image", "BraTS_GLI_2_image", "BraTS_GLI_2_image_0001"], f"Unexpected IDs: {ids}"

    # Batch organization in nnU-Net style:
    # 1) per_case -> flat labels/BraTS_GLI_1_image.nii.gz + per_case/BraTS_GLI_1_image/<task>/BraTS_GLI_1_image.nii.gz
    m = np.zeros((8, 8, 8), dtype=np.uint8)
    m[1:4, 1:4, 1:4] = 1
    m[5:7, 5:7, 5:7] = 2
    mp = _make_nifti_with_dirty_header(tmp_path / "raw_pred.nii.gz", m)
    lm = {
        1: {"key": "liver", "en": "liver", "zh": "肝脏"},
        2: {"key": "spleen", "en": "spleen", "zh": "脾脏"},
    }
    out_per_case = tmp_path / "out_nnunet_per_case"
    man_pc = organize_batch_labels(
        [{"case_id": "BraTS_GLI_1_image", "task_tag": "monai_whole_brain_mri", "source_path": str(folder / "BraTS_GLI_1_image_0000.nii.gz"), "mask_path": mp, "label_map": lm}],
        out_dir=out_per_case,
        organization="per_case",
        naming_style="nnunet",
        deidentify=True,
    )
    flat_lbl = out_per_case / "labels" / "BraTS_GLI_1_image.nii.gz"
    pc_lbl = out_per_case / "per_case" / "BraTS_GLI_1_image" / "monai_whole_brain_mri" / "BraTS_GLI_1_image.nii.gz"
    assert flat_lbl.is_file(), f"Expected exact nnU-Net label {flat_lbl}"
    assert pc_lbl.is_file()
    _assert_clean_header(flat_lbl)
    assert should_skip_existing_case(
        out_per_case, "BraTS_GLI_1_image", "monai_whole_brain_mri", naming_style="nnunet",
        source_path=str(folder / "BraTS_GLI_1_image_0000.nii.gz"),
    ) is True
    assert should_skip_existing_case(
        out_per_case, "BraTS_GLI_1_image", "monai_whole_brain_mri", naming_style="nnunet",
        source_path=str(folder / "BraTS_GLI_2_image_0000.nii.gz"),
    ) is False

    # 2) by_class -> by_class/liver/BraTS_GLI_1_image.nii.gz (exact 1-to-1 nnU-Net correspondence!)
    out_by_cls = tmp_path / "out_nnunet_by_class"
    organize_batch_labels(
        [{"case_id": "BraTS_GLI_1_image", "task_tag": "ts_total", "mask_path": mp, "label_map": lm}],
        out_dir=out_by_cls,
        organization="by_class",
        naming_style="nnunet",
        deidentify=True,
    )
    assert (out_by_cls / "by_class" / "liver" / "BraTS_GLI_1_image.nii.gz").is_file()
    assert (out_by_cls / "by_class" / "spleen" / "BraTS_GLI_1_image.nii.gz").is_file()
    _assert_clean_header(out_by_cls / "by_class" / "liver" / "BraTS_GLI_1_image.nii.gz")

    # 3) Single-case compose_multi_task_outputs in nnU-Net style -> BraTS_GLI_1_image.nii.gz (ZERO hash!)
    out_single = tmp_path / "BraTS_GLI_1_image"
    comp = compose_multi_task_outputs(
        [{"task_tag": "monai_whole_brain_mri", "mask_path": mp, "label_map": lm}],
        out_single,
        mode="single_nifti",
        deidentify=True,
        naming_style="nnunet",
        case_prefix="BraTS_GLI_1_image",
    )
    assert Path(comp["merged_mask_path"]).name == "BraTS_GLI_1_image.nii.gz"
    _assert_clean_header(Path(comp["merged_mask_path"]))


def test_label_review_preview_clear_delete_and_single_nifti_default(tmp_path: Path):
    import urllib.error
    import urllib.request

    # 1. Verify UI defaults to single_nifti, exposes load/clear/delete/reseg + custom high-contrast confirm modal (no native window.confirm!)
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert '<option value="single_nifti" selected>' in html
    for ctrl in ('id="btn-pick-mask"', 'id="btn-clear-mask"', 'id="btn-delete-mask"', 'id="btn-reseg-current"', 'id="confirm-modal"'):
        assert ctrl in html
    app_js = (PROJECT_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")
    assert "window.confirm(" not in app_js and "window.alert(" not in app_js and "window.prompt(" not in app_js

    # 2. HTTP end-to-end test: preview-case, load-mask, shape guard, mask clear, safe delete vs 403 source protection
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from local_server import LocalWorkstationServer

    src_img = _make_nifti_with_dirty_header(tmp_path / "BraTS_GLI_1_image_0000.nii.gz", np.ones((8, 8, 8), dtype=np.float32))
    wrong_shape_mask = _make_nifti_with_dirty_header(tmp_path / "wrong.nii.gz", np.ones((6, 6, 6), dtype=np.uint8))

    srv = LocalWorkstationServer(PROJECT_ROOT)
    base_url = srv.start().rstrip("/")
    sess_file = PROJECT_ROOT / "cache" / "last_session.json"
    sess_backup = sess_file.read_bytes() if sess_file.is_file() else None

    # Stage a generated label with real SegTool manifest provenance via organize_batch_labels
    test_batch_out = PROJECT_ROOT / "outputs" / "_pytest_review_tmp"
    raw_pred = tmp_path / "raw_pred_review.nii.gz"
    m_arr = np.zeros((8, 8, 8), dtype=np.uint8)
    m_arr[2:5, 2:5, 2:5] = 1
    _make_nifti_with_dirty_header(raw_pred, m_arr)
    organize_batch_labels(
        [{"case_id": "BraTS_GLI_1_image", "task_tag": "monai_whole_brain_mri", "source_path": str(src_img), "mask_path": raw_pred, "label_map": {1: {"key": "liver", "en": "liver", "zh": "肝脏"}}}],
        out_dir=test_batch_out,
        organization="per_case",
        naming_style="nnunet",
        deidentify=True,
    )
    out_lbl = test_batch_out / "labels" / "BraTS_GLI_1_image.nii.gz"
    assert out_lbl.is_file()

    def _post(path: str, body: dict):
        req = urllib.request.Request(
            base_url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # Preview batch case -> loads image AND automatically finds & overlays labels/BraTS_GLI_1_image.nii.gz!
        prev = _post("/api/batch/preview-case", {
            "case_id": "BraTS_GLI_1_image",
            "path": str(src_img),
            "batch_out_dir": str(test_batch_out),
        })
        assert prev["ok"] is True
        assert prev["has_mask"] is True
        assert prev["can_delete"] is True
        assert prev["mask"]["labels_count"] == 1
        assert srv.state.volume is not None and srv.state.mask is not None

        # Shape mismatch mask -> HTTP 400
        try:
            _post("/api/load-mask", {"path": str(wrong_shape_mask)})
            assert False, "Expected HTTP 400 for shape mismatch"
        except urllib.error.HTTPError as he:
            assert he.code == 400

        # Affine mismatch mask (same shape, different spacing) -> HTTP 400
        wrong_aff_mask = _make_nifti_with_dirty_header(
            tmp_path / "wrong_aff.nii.gz",
            np.ones((8, 8, 8), dtype=np.uint8),
            affine=np.diag([2.5, 2.5, 5.0, 1.0]),
        )
        try:
            _post("/api/load-mask", {"path": str(wrong_aff_mask)})
            assert False, "Expected HTTP 400 for affine mismatch"
        except urllib.error.HTTPError as he:
            assert he.code == 400

        # Clear mask -> zeroes state.mask while keeping image loaded and file untouched on disk!
        clr = _post("/api/mask/clear", {})
        assert clr["cleared"] is True
        assert srv.state.mask is None
        assert srv.state.volume is not None
        assert out_lbl.is_file()

        # Reload mask manually via /api/load-mask
        reloaded = _post("/api/load-mask", {"path": str(out_lbl)})
        assert reloaded["ok"] is True and reloaded["can_delete"] is True
        assert srv.state.mask is not None

        # Refuse deleting original source image (HTTP 403!)
        try:
            _post("/api/mask/delete", {"mask_path": str(src_img)})
            assert False, "Expected HTTP 403 when attempting to delete source image"
        except urllib.error.HTTPError as he:
            assert he.code == 403
        assert src_img.is_file()

        # Refuse deleting an unrelated NIfTI EVEN INSIDE outputs/.../labels/ when NOT owned by manifest (HTTP 403!)
        unrelated_out = test_batch_out / "labels" / "_pytest_unrelated_stranger.nii.gz"
        _make_nifti_with_dirty_header(unrelated_out, np.zeros((4, 4, 4), dtype=np.uint8))
        try:
            try:
                _post("/api/mask/delete", {"mask_path": str(unrelated_out)})
                assert False, "Expected HTTP 403 for unowned file inside labels/"
            except urllib.error.HTTPError as he:
                assert he.code == 403
            assert unrelated_out.is_file()
        finally:
            unrelated_out.unlink(missing_ok=True)

        # Prefix-collision protection: deleting BraTS_GLI_1_image MUST NOT delete BraTS_GLI_1_image_10!
        sibling_bc = test_batch_out / "by_class" / "liver" / "BraTS_GLI_1_image_10.nii.gz"
        _make_nifti_with_dirty_header(sibling_bc, m_arr)

        # Delete generated output label -> unlinks ONLY exact target & clears state.mask while keeping source & sibling intact!
        dres = _post("/api/mask/delete", {"mask_path": str(out_lbl), "case_id": "BraTS_GLI_1_image", "batch_out_dir": str(test_batch_out)})
        assert dres["ok"] is True and dres["cleared"] is True
        assert not out_lbl.exists()
        assert src_img.is_file()
        assert sibling_bc.is_file(), "Prefix-collision bug: sibling case BraTS_GLI_1_image_10 must NOT be deleted!"
        assert srv.state.mask is None
        assert srv.state.volume is not None
    finally:
        srv.stop()
        import shutil
        shutil.rmtree(test_batch_out, ignore_errors=True)


def test_clean_mode_pure_labels_only_and_ledger_delete(tmp_path: Path):
    import shutil
    import time
    import urllib.error
    import urllib.request
    from unittest.mock import patch

    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'id="chk-clean-mode"' in html

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from local_server import LocalWorkstationServer

    in_dir = tmp_path / "clean_inputs"
    in_dir.mkdir()
    img1 = _make_nifti_with_dirty_header(in_dir / "BraTS_GLI_1_image_0000.nii.gz", np.ones((8, 8, 8), dtype=np.float32))
    img2 = _make_nifti_with_dirty_header(in_dir / "BraTS_GLI_2_image_0000.nii.gz", np.ones((8, 8, 8), dtype=np.float32))

    fake_mask_src = tmp_path / "fake_clean_pred.nii.gz"
    m_arr = np.zeros((8, 8, 8), dtype=np.uint8)
    m_arr[2:5, 2:5, 2:5] = 1
    _make_nifti_with_dirty_header(fake_mask_src, m_arr)

    def _fake_exec(**kwargs):
        out_p = Path(kwargs["payload"]["output_dir"]) / "segmentation_multilabel.nii.gz"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(fake_mask_src.read_bytes())
        return ({"primary_mask_path": str(out_p), "label_map": {"1": {"key": "liver", "en": "liver", "zh": "肝脏"}}}, "local:mock")

    srv = LocalWorkstationServer(PROJECT_ROOT)
    base_url = srv.start().rstrip("/")
    sess_file = PROJECT_ROOT / "cache" / "last_session.json"
    sess_backup = sess_file.read_bytes() if sess_file.is_file() else None

    def _post(path: str, body: dict):
        req = urllib.request.Request(
            base_url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    def _get(path: str):
        with urllib.request.urlopen(base_url + path, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    clean_single_out = PROJECT_ROOT / "outputs" / "_pytest_clean_single"
    clean_batch_out = PROJECT_ROOT / "outputs" / "_pytest_clean_batch"
    clean_cls_out = PROJECT_ROOT / "outputs" / "_pytest_clean_by_class"
    for d in (clean_single_out, clean_batch_out, clean_cls_out):
        shutil.rmtree(d, ignore_errors=True)

    try:
        with patch("local_server.preflight_engine_runtime", return_value=("local_fallback", "local:mock")):
            with patch("local_server.execute_engine_job", side_effect=_fake_exec):
                # 1. Single-case clean mode -> ONLY BraTS_GLI_1_image.nii.gz, ZERO reports/PNGs/JSONs/temp dirs!
                _post("/api/load-image", {"path": str(img1)})
                _post("/api/segment/start", {
                    "engine": "totalsegmentator",
                    "task": "liver_segments",
                    "models": [{"id": "ts_liver_segments", "engine": "totalsegmentator", "task": "liver_segments", "params": {}}],
                    "label_output_mode": "single_nifti",
                    "naming_style": "nnunet",
                    "output_dir": str(clean_single_out),
                    "existing_policy": "overwrite",
                    "auto_download": False,
                    "privacy_deidentify": True,
                    "clean_mode": True,
                })
                for _ in range(50):
                    j = _get("/api/segment/status")["job"]
                    if j.get("state") in ("completed", "failed"):
                        break
                    time.sleep(0.1)
                assert j["state"] == "completed", f"Clean single failed: {j}"
                single_entries = sorted(p.relative_to(clean_single_out).as_posix() for p in clean_single_out.rglob("*"))
                assert single_entries == ["BraTS_GLI_1_image.nii.gz"], f"Clean single dir not pure: {single_entries}"
                _assert_clean_header(clean_single_out / "BraTS_GLI_1_image.nii.gz")

                # 2. Batch per_case clean mode -> ONLY BraTS_GLI_1_image.nii.gz & BraTS_GLI_2_image.nii.gz!
                cases = [
                    {"id": "BraTS_GLI_1_image", "name": img1.name, "path": str(img1), "kind": "volume"},
                    {"id": "BraTS_GLI_2_image", "name": img2.name, "path": str(img2), "kind": "volume"},
                ]
                _post("/api/batch/start", {
                    "cases": cases,
                    "models": [{"id": "ts_liver_segments", "engine": "totalsegmentator", "task": "liver_segments", "params": {}}],
                    "organization": "per_case",
                    "naming_style": "nnunet",
                    "output_dir": str(clean_batch_out),
                    "existing_policy": "overwrite",
                    "auto_download": False,
                    "privacy_deidentify": True,
                    "clean_mode": True,
                })
                for _ in range(50):
                    b = _get("/api/batch/status")["batch"]
                    if b.get("state") in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.1)
                assert b["state"] == "completed" and b["succeeded"] == 2 and b["failed"] == 0, f"Clean batch failed: {b}"
                batch_entries = sorted(p.relative_to(clean_batch_out).as_posix() for p in clean_batch_out.rglob("*"))
                assert batch_entries == ["BraTS_GLI_1_image.nii.gz", "BraTS_GLI_2_image.nii.gz"], f"Clean batch dir not pure: {batch_entries}"

                # 3. Preview & safe ledger-backed delete on clean-mode batch label + 403 on stray unowned file
                prev = _post("/api/batch/preview-case", {
                    "case_id": "BraTS_GLI_1_image",
                    "path": str(img1),
                    "batch_out_dir": str(clean_batch_out),
                })
                assert prev["has_mask"] is True and prev["can_delete"] is True

                stray = clean_batch_out / "unowned_raw.nii.gz"
                _make_nifti_with_dirty_header(stray, m_arr)
                try:
                    _post("/api/mask/delete", {"mask_path": str(stray)})
                    assert False, "Expected HTTP 403 for unowned stray file in clean output dir"
                except urllib.error.HTTPError as he:
                    assert he.code == 403
                stray.unlink(missing_ok=True)

                dres = _post("/api/mask/delete", {
                    "mask_path": str(clean_batch_out / "BraTS_GLI_1_image.nii.gz"),
                    "case_id": "BraTS_GLI_1_image",
                    "batch_out_dir": str(clean_batch_out),
                })
                assert dres["ok"] is True and dres["cleared"] is True
                assert not (clean_batch_out / "BraTS_GLI_1_image.nii.gz").exists()
                assert (clean_batch_out / "BraTS_GLI_2_image.nii.gz").is_file()

                # Same-path manual replacement protection: replacing BraTS_GLI_2_image.nii.gz with a manual mask MUST block delete (HTTP 403)!
                manual_arr = np.zeros((8, 8, 8), dtype=np.uint8)
                manual_arr[1:7, 1:7, 1:7] = 2
                _make_nifti_with_dirty_header(clean_batch_out / "BraTS_GLI_2_image.nii.gz", manual_arr)
                try:
                    _post("/api/mask/delete", {"mask_path": str(clean_batch_out / "BraTS_GLI_2_image.nii.gz")})
                    assert False, "Expected HTTP 403 when generated label was replaced by manual mask at same path"
                except urllib.error.HTTPError as he:
                    assert he.code == 403
                assert (clean_batch_out / "BraTS_GLI_2_image.nii.gz").is_file()

                # 4. Batch by_class clean mode -> ONLY liver/<case>.nii.gz, ZERO JSONs!
                _post("/api/batch/start", {
                    "cases": cases[:1],
                    "models": [{"id": "ts_liver_segments", "engine": "totalsegmentator", "task": "liver_segments", "params": {}}],
                    "organization": "by_class",
                    "naming_style": "nnunet",
                    "output_dir": str(clean_cls_out),
                    "existing_policy": "overwrite",
                    "auto_download": False,
                    "privacy_deidentify": True,
                    "clean_mode": True,
                })
                for _ in range(50):
                    b2 = _get("/api/batch/status")["batch"]
                    if b2.get("state") in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.1)
                assert b2["state"] == "completed" and b2["succeeded"] == 1
                cls_files = sorted(p.relative_to(clean_cls_out).as_posix() for p in clean_cls_out.rglob("*") if p.is_file())
                assert cls_files == ["liver/BraTS_GLI_1_image.nii.gz"], f"Clean by_class dir not pure: {cls_files}"
    finally:
        srv.stop()
        shutil.rmtree(clean_single_out, ignore_errors=True)
        shutil.rmtree(clean_batch_out, ignore_errors=True)
        shutil.rmtree(clean_cls_out, ignore_errors=True)


def test_top_level_only_scan_and_preexisting_label_skip(tmp_path: Path):
    import shutil
    import time
    import urllib.request
    from unittest.mock import patch

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from local_server import LocalWorkstationServer

    img_root = tmp_path / "imagesTr"
    _make_nifti_with_dirty_header(img_root / "LPCD101-image_0000.nii.gz", np.ones((8, 8, 8), dtype=np.float32))
    _make_nifti_with_dirty_header(img_root / "NRm324-image_0000.nii.gz", np.ones((8, 8, 8), dtype=np.float32))
    # Nested level-2 and level-3 images that MUST be skipped when recursive=False (default!)
    _make_nifti_with_dirty_header(img_root / "images" / "nested_lvl2_0000.nii.gz", np.ones((8, 8, 8), dtype=np.float32))
    _make_nifti_with_dirty_header(img_root / "images" / "deep" / "nested_lvl3_0000.nii.gz", np.ones((8, 8, 8), dtype=np.float32))

    # Pre-existing label created OUTSIDE SegTool (not in ledger!)
    out_dir = tmp_path / "labelsTr_lungnodules"
    m_arr = np.zeros((8, 8, 8), dtype=np.uint8)
    m_arr[2:5, 2:5, 2:5] = 1
    _make_nifti_with_dirty_header(out_dir / "LPCD101-image.nii.gz", m_arr)

    fake_pred = tmp_path / "fake_pred.nii.gz"
    _make_nifti_with_dirty_header(fake_pred, m_arr)
    executed_inputs = []

    def _fake_exec(**kwargs):
        executed_inputs.append(kwargs["payload"]["input_path"])
        out_p = Path(kwargs["payload"]["output_dir"]) / "segmentation_multilabel.nii.gz"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(fake_pred.read_bytes())
        return ({"primary_mask_path": str(out_p), "label_map": {"1": {"key": "lung_nodules", "en": "lung_nodules", "zh": "肺结节"}}}, "local:mock")

    srv = LocalWorkstationServer(PROJECT_ROOT)
    base_url = srv.start().rstrip("/")
    sess_file = PROJECT_ROOT / "cache" / "last_session.json"
    sess_backup = sess_file.read_bytes() if sess_file.is_file() else None

    def _post(path: str, body: dict):
        req = urllib.request.Request(base_url + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    def _get(path: str):
        with urllib.request.urlopen(base_url + path, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # 1. Default /api/load-folder scans ONLY top-level directory (2 files, skips level-2/3 subdirs!)
        scan_top = _post("/api/load-folder", {"folder": str(img_root)})
        assert scan_top["count"] == 2
        assert [c["id"] for c in scan_top["cases"]] == ["LPCD101-image", "NRm324-image"]

        # Explicit recursive=True includes nested subdirs
        scan_rec = _post("/api/load-folder", {"folder": str(img_root), "recursive": True})
        assert scan_rec["count"] == 4

        # 2. Clean-mode batch skips pre-existing LPCD101-image.nii.gz and ONLY infers NRm324-image!
        with patch("local_server.preflight_engine_runtime", return_value=("local_fallback", "local:mock")):
            with patch("local_server.execute_engine_job", side_effect=_fake_exec):
                _post("/api/batch/start", {
                    "cases": scan_top["cases"],
                    "models": [{"id": "ts_lung_nodules", "engine": "totalsegmentator", "task": "lung_nodules", "params": {}}],
                    "organization": "per_case",
                    "naming_style": "nnunet",
                    "output_dir": str(out_dir),
                    "existing_policy": "skip",
                    "auto_download": False,
                    "privacy_deidentify": True,
                    "clean_mode": True,
                })
                for _ in range(50):
                    b = _get("/api/batch/status")["batch"]
                    if b.get("state") in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.1)
                assert b["state"] == "completed", f"Unexpected batch state: {b}"
                assert b["skipped"] == 1
                assert b["succeeded"] == 1
                assert b["failed"] == 0
                assert len(executed_inputs) == 1
                assert sorted(p.name for p in out_dir.iterdir()) == ["LPCD101-image.nii.gz", "NRm324-image.nii.gz"]
                # Verify live-preview metadata (latest_completed_case + completed_case_ids) and focus_voxel on preview-case!
                latest_c = b.get("latest_completed_case")
                assert latest_c is not None and latest_c["case_id"] == "NRm324-image" and latest_c["seq"] >= 1
                assert "NRm324-image" in (b.get("completed_case_ids") or [])
                boot_tok = _get("/api/bootstrap")["preview_token"]
                prev_live = _post("/api/batch/preview-case", {
                    "case_id": latest_c["case_id"],
                    "path": latest_c["path"],
                    "mask_path": latest_c["mask_path"],
                    "batch_out_dir": str(out_dir),
                    "preview_token": boot_tok,
                })
                assert prev_live["ok"] is True and prev_live["has_mask"] is True
                assert prev_live["mask"]["focus_voxel"] == [3, 3, 3]
                cur_tok = prev_live["preview_token"]
                assert cur_tok > boot_tok

                # 1) Stale preview_token from earlier request or previous page load MUST be rejected (HTTP 409)
                import urllib.error as _uerr
                try:
                    _post("/api/batch/preview-case", {
                        "case_id": "LPCD101-image",
                        "path": str(img_root / "LPCD101-image_0000.nii.gz"),
                        "batch_out_dir": str(out_dir),
                        "preview_token": boot_tok,
                    })
                    assert False, "Expected HTTP 409 for stale preview_token"
                except _uerr.HTTPError as he:
                    assert he.code == 409
                assert srv.state.current_mask_path == Path(latest_c["mask_path"]).resolve()

                # 2) Invalidation without replacement (/api/batch/preview-cancel) blocks delayed in-flight commit!
                cancel_res = _post("/api/batch/preview-cancel", {})
                assert cancel_res["preview_token"] > cur_tok
                try:
                    _post("/api/batch/preview-case", {
                        "case_id": "LPCD101-image",
                        "path": str(img_root / "LPCD101-image_0000.nii.gz"),
                        "batch_out_dir": str(out_dir),
                        "preview_token": cur_tok,
                    })
                    assert False, "Expected HTTP 409 after preview-cancel invalidation"
                except _uerr.HTTPError as he:
                    assert he.code == 409
                assert srv.state.current_mask_path == Path(latest_c["mask_path"]).resolve()

                # 3) Concurrent reverse-completion race: slow preview A starts, newer preview B starts & commits,
                #    then A finishes -> A MUST return 409 and HubState MUST remain completely at B (atomic image+mask)!
                import threading as _th
                entered_a = _th.Event()
                allow_a_finish = _th.Event()
                orig_atomic = srv.state.load_case_preview_atomic
                race_codes = []

                def _hooked_atomic(img_p, *a, **kw):
                    if Path(img_p).name == "LPCD101-image_0000.nii.gz":
                        entered_a.set()
                        allow_a_finish.wait(timeout=5.0)
                    return orig_atomic(img_p, *a, **kw)

                def _run_slow_a():
                    try:
                        _post("/api/batch/preview-case", {
                            "case_id": "LPCD101-image",
                            "path": str(img_root / "LPCD101-image_0000.nii.gz"),
                            "batch_out_dir": str(out_dir),
                            "preview_token": cancel_res["preview_token"],
                        })
                        race_codes.append(200)
                    except _uerr.HTTPError as he:
                        race_codes.append(he.code)

                with patch.object(srv.state, "load_case_preview_atomic", side_effect=_hooked_atomic):
                    t_a = _th.Thread(target=_run_slow_a)
                    t_a.start()
                    assert entered_a.wait(timeout=5.0)
                    # Newer preview B claims the next server token and commits atomically BEFORE A resumes
                    res_b = _post("/api/batch/preview-case", {
                        "case_id": "NRm324-image",
                        "path": str(img_root / "NRm324-image_0000.nii.gz"),
                        "batch_out_dir": str(out_dir),
                    })
                    assert res_b["ok"] is True
                    allow_a_finish.set()
                    t_a.join(timeout=5.0)
                assert race_codes == [409], f"Expected slower preview A to return 409, got {race_codes}"
                assert srv.state.current_input_path == (img_root / "NRm324-image_0000.nii.gz").resolve()
                assert srv.state.current_mask_path == (out_dir / "NRm324-image.nii.gz").resolve()

        # Verify UI exposes direct return-to-workspace button + live preview mode selector + unambiguous top-level scan scope
        html_ui = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        assert 'id="btn-home-return-ws"' in html_ui
        assert 'id="sel-live-preview"' in html_ui
        assert 'id="live-preview-pill"' in html_ui
        assert 'id="sel-scan-scope"' in html_ui
        assert 'value="top_only" selected' in html_ui

        # 3. Verify truncated valid-gzip NIfTI (valid header + partial voxel payload) is REJECTED by _is_valid_nifti_header!
        import gzip as _gzip
        good_raw = _gzip.decompress((out_dir / "LPCD101-image.nii.gz").read_bytes())
        trunc_nii = tmp_path / "truncated_valid_gzip.nii.gz"
        with _gzip.open(trunc_nii, "wb") as gz_out:
            gz_out.write(good_raw[:362])  # valid 352-byte header + only 10 voxel bytes instead of 512!
        assert srv.state._is_valid_nifti_header(out_dir / "LPCD101-image.nii.gz") is True
        assert srv.state._is_valid_nifti_header(trunc_nii) is False
    finally:
        srv.stop()
        shutil.rmtree(out_dir, ignore_errors=True)
        if sess_backup is not None:
            sess_file.write_bytes(sess_backup)
        elif sess_file.exists():
            sess_file.unlink(missing_ok=True)


def test_session_persistence_across_server_restarts(tmp_path: Path):
    import urllib.request

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from local_server import LocalWorkstationServer

    sess_file = PROJECT_ROOT / "cache" / "last_session.json"
    backup = sess_file.read_bytes() if sess_file.is_file() else None

    fake_img_dir = tmp_path / "imagesTr"
    fake_out_dir = tmp_path / "labelsTr_lungnodules"
    fake_img_dir.mkdir()
    fake_out_dir.mkdir()

    def _post(url: str, path: str, body: dict):
        req = urllib.request.Request(url + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    def _get(url: str, path: str):
        with urllib.request.urlopen(url + path, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # Server 1 saves session on random port 1
        srv1 = LocalWorkstationServer(PROJECT_ROOT)
        u1 = srv1.start().rstrip("/")
        try:
            res = _post(u1, "/api/session/save", {
                "last_batch_folder": str(fake_img_dir),
                "scan_recursive": False,
                "output_dir": str(fake_out_dir),
                "selected_model_ids": ["ts_lung_nodules"],
                "selected_sublabels": {"ts_lung_nodules": ["lung_nodules"]},
                "label_mode": "single_nifti",
                "naming_style": "nnunet",
                "clean_mode": True,
                "skip_existing": True,
            })
            assert res["ok"] is True
        finally:
            srv1.stop()

        # Server 2 starts fresh on random port 2 -> /api/bootstrap MUST restore everything!
        srv2 = LocalWorkstationServer(PROJECT_ROOT)
        u2 = srv2.start().rstrip("/")
        try:
            boot = _get(u2, "/api/bootstrap")
            s = boot["session"]
            assert s["last_batch_folder"] == str(fake_img_dir)
            assert s["last_batch_folder_exists"] is True
            assert s["scan_recursive"] is False
            assert s["output_dir"] == str(fake_out_dir)
            assert s["selected_model_ids"] == ["ts_lung_nodules"]
            assert s["selected_sublabels"] == {"ts_lung_nodules": ["lung_nodules"]}
            assert s["clean_mode"] is True
            assert s["skip_existing"] is True
        finally:
            srv2.stop()
    finally:
        if backup is not None:
            sess_file.write_bytes(backup)
        elif sess_file.exists():
            sess_file.unlink(missing_ok=True)


def test_smart_label_fallback_naming_and_self_overwrite_guard(tmp_path: Path):
    from label_composer import derive_default_label_filename, derive_nnunet_case_id, is_nnunet_channel_filename
    from batch_io import organize_batch_labels_clean

    # 1. nnU-Net _0000 -> strip _0000 -> <case>.nii.gz
    assert is_nnunet_channel_filename("LPCD101-image_0000.nii.gz") is True
    assert derive_default_label_filename("LPCD101-image", "LPCD101-image_0000.nii.gz", "nnunet") == "LPCD101-image.nii.gz"

    # 2. Non-nnU-Net inputs -> <orig>_label.nii.gz (and no double _label_label!)
    assert is_nnunet_channel_filename("chest_ct.nii.gz") is False
    assert is_nnunet_channel_filename("busi_01.png") is False
    assert derive_default_label_filename("chest_ct", "chest_ct.nii.gz", "nnunet") == "chest_ct_label.nii.gz"
    assert derive_default_label_filename("busi_01", "busi_01.png", "nnunet") == "busi_01_label.nii.gz"
    assert derive_default_label_filename("series_01", "series_01", "nnunet") == "series_01_label.nii.gz"
    assert derive_default_label_filename("scan_label", "scan_label.nii.gz", "nnunet") == "scan_label.nii.gz"

    # 3. Clean export respects _label fallback AND never overwrites a source file already ending in _label
    src_dir = tmp_path / "inputs"
    src_dir.mkdir()
    src_normal = _make_nifti_with_dirty_header(src_dir / "patient_ct.nii.gz", np.ones((8, 8, 8), dtype=np.float32))
    src_already_lbl = _make_nifti_with_dirty_header(src_dir / "scan_label.nii.gz", np.full((8, 8, 8), 42.0, dtype=np.float32))
    pred_arr = np.zeros((8, 8, 8), dtype=np.uint8)
    pred_arr[2:5, 2:5, 2:5] = 1
    pred_p = _make_nifti_with_dirty_header(tmp_path / "pred.nii.gz", pred_arr)

    out_clean = tmp_path / "out_clean"
    res1 = organize_batch_labels_clean(
        [{"case_id": derive_nnunet_case_id(src_normal), "task_tag": "ts_total", "source_path": str(src_normal), "mask_path": pred_p}],
        out_dir=out_clean,
        organization="per_case",
        naming_style="nnunet",
        deidentify=True,
    )
    assert Path(res1["written_records"][0]["path"]).name == "patient_ct_label.nii.gz"

    # Outputting into the SAME directory as `scan_label.nii.gz` MUST disambiguate instead of overwriting source!
    res_self = organize_batch_labels_clean(
        [{"case_id": derive_nnunet_case_id(src_already_lbl), "task_tag": "ts_total", "source_path": str(src_already_lbl), "mask_path": pred_p}],
        out_dir=src_dir,
        organization="per_case",
        naming_style="nnunet",
        deidentify=True,
    )
    written_p = Path(res_self["written_records"][0]["path"])
    assert written_p.resolve() != src_already_lbl.resolve()
    assert np.allclose(np.asarray(nib.load(str(src_already_lbl)).dataobj), 42.0)


def test_inspect_drop_all_modes_and_dicom_grouping(tmp_path: Path):
    import urllib.error
    import urllib.request

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from local_server import LocalWorkstationServer

    # Create fixtures: single NIfTI, unsupported txt, pure DICOM dir, mixed dir (17 DICOM + 1 NIfTI)
    single_nii = _make_nifti_with_dirty_header(tmp_path / "single_ct.nii.gz", np.ones((8, 8, 8), dtype=np.float32))
    bad_txt = tmp_path / "notes.txt"
    bad_txt.write_text("not an image", encoding="utf-8")

    dcm_dir = tmp_path / "pure_dcm"
    dcm_dir.mkdir()
    for i in range(3):
        (dcm_dir / f"img_{i:03d}.dcm").write_bytes(b"\x00" * 128 + b"DICM" + b"\x00" * 32)

    mixed_dir = tmp_path / "mixed_drop"
    mixed_dir.mkdir()
    mixed_paths = []
    for i in range(17):
        fp = mixed_dir / f"slice_{i:03d}.dcm"
        fp.write_bytes(b"\x00" * 128 + b"DICM" + b"\x00" * 32)
        mixed_paths.append(str(fp))
    extra_nii = _make_nifti_with_dirty_header(mixed_dir / "extra_vol.nii.gz", np.ones((8, 8, 8), dtype=np.float32))
    mixed_paths.append(str(extra_nii))

    batch_dir = tmp_path / "batch_vols"
    _make_nifti_with_dirty_header(batch_dir / "v1.nii.gz", np.ones((8, 8, 8), dtype=np.float32))
    _make_nifti_with_dirty_header(batch_dir / "v2.nii.gz", np.ones((8, 8, 8), dtype=np.float32))

    srv = LocalWorkstationServer(PROJECT_ROOT)
    base = srv.start().rstrip("/")

    def _post(ep: str, body: dict):
        req = urllib.request.Request(base + ep, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        r_single = _post("/api/inspect-drop", {"paths": [str(single_nii)]})
        assert r_single["action"] == "single_file"

        r_dcm = _post("/api/inspect-drop", {"paths": [str(dcm_dir)]})
        assert r_dcm["action"] == "dicom_dir"

        r_batch = _post("/api/inspect-drop", {"paths": [str(batch_dir)]})
        assert r_batch["action"] == "batch_folder"

        # 17 DICOM files + 1 NIfTI in same dir MUST NOT misroute to dicom_dir; groups DICOMs into 1 case + 1 NIfTI!
        r_mixed = _post("/api/inspect-drop", {"paths": mixed_paths})
        assert r_mixed["action"] == "multi_files"
        assert r_mixed["count"] == 2
        kinds = sorted(c["kind"] for c in r_mixed["cases"])
        assert kinds == ["dicom_dir", "volume"]
        assert all(isinstance(c.get("size_mb"), (int, float)) for c in r_mixed["cases"])

        # Unsupported extension -> HTTP 400
        try:
            _post("/api/inspect-drop", {"paths": [str(bad_txt)]})
            assert False, "Expected HTTP 400 for unsupported file drop"
        except urllib.error.HTTPError as he:
            assert he.code == 400
    finally:
        srv.stop()


def test_all_20_public_demos_load_cleanly():
    import urllib.request

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from local_server import LocalWorkstationServer

    srv = LocalWorkstationServer(PROJECT_ROOT)
    base = srv.start().rstrip("/")
    try:
        with urllib.request.urlopen(base + "/api/demos", timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))
        demos = data["demos"]
        by_mod = {"ct": 0, "mri": 0, "us": 0}
        for d in demos:
            by_mod[d["modality"]] = by_mod.get(d["modality"], 0) + 1
        assert len(demos) == 18, f"Expected 18 curated stable demos, got {len(demos)}"
        assert by_mod["ct"] == 7 and by_mod["mri"] == 4 and by_mod["us"] == 7, f"Counts: {by_mod}"

        for d in demos:
            req = urllib.request.Request(
                base + "/api/load-demo",
                data=json.dumps({"kind": d["modality"], "demo_id": d["demo_id"]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=25) as r:
                res = json.loads(r.read().decode("utf-8"))
            assert res.get("ok") is True, f"Demo {d['demo_id']} failed: {res}"
            assert res.get("image") and res.get("mask") and res["mask"]["labels_count"] >= 1
    finally:
        srv.stop()


def test_multi_model_merge_strategies_and_dkfz_lung_registry(tmp_path: Path):
    from label_composer import compose_multi_task_outputs

    # 3 overlapping 3D nodule predictions: m1=[1:5], m2=[3:7], m3=[4:7]
    a1 = np.zeros((8, 8, 8), dtype=np.uint8)
    a2 = np.zeros((8, 8, 8), dtype=np.uint8)
    a3 = np.zeros((8, 8, 8), dtype=np.uint8)
    a1[1:5, 2:6, 2:6] = 1
    a2[3:7, 2:6, 2:6] = 1
    a3[4:7, 2:6, 2:6] = 1

    p1 = _make_nifti_with_dirty_header(tmp_path / "m1.nii.gz", a1)
    p2 = _make_nifti_with_dirty_header(tmp_path / "m2.nii.gz", a2)
    p3 = _make_nifti_with_dirty_header(tmp_path / "m3.nii.gz", a3)
    items = [
        {"task_tag": "ts_lung_nodules", "mask_path": p1, "label_map": {1: {"key": "nodule", "en": "nodule", "zh": "肺结节"}}},
        {"task_tag": "nnunet_lidc_nodules", "mask_path": p2, "label_map": {1: {"key": "nodule", "en": "nodule", "zh": "肺结节"}}},
        {"task_tag": "nnunet_msd_lung", "mask_path": p3, "label_map": {1: {"key": "nodule", "en": "nodule", "zh": "肺结节"}}},
    ]

    # 1) distinct: disambiguates identical zh names & keeps 3 global IDs
    c_dist = compose_multi_task_outputs(items, tmp_path / "out_dist", mode="single_nifti", naming_style="nnunet", case_prefix="ct01", source_path="ct01.nii.gz", merge_strategy="distinct")
    assert Path(c_dist["merged_mask_path"]).name == "ct01_label.nii.gz"
    assert len(c_dist["merged_label_map"]) == 3
    assert any("[ts_lung_nodules]" in v["zh"] for v in c_dist["merged_label_map"].values())

    # 2) union: OR across all 3 models -> x in [1..6]
    c_uni = compose_multi_task_outputs(items, tmp_path / "out_uni", mode="single_nifti", naming_style="nnunet", case_prefix="ct01", source_path="ct01.nii.gz", merge_strategy="union")
    u_arr = np.asarray(nib.load(c_uni["merged_mask_path"]).dataobj)
    assert int(np.count_nonzero(u_arr == 1)) == int(np.count_nonzero((a1 > 0) | (a2 > 0) | (a3 > 0)))

    # 3) vote: strict majority >=2/3 -> x in [3..6]
    c_vote = compose_multi_task_outputs(items, tmp_path / "out_vote", mode="single_nifti", naming_style="nnunet", case_prefix="ct01", source_path="ct01.nii.gz", merge_strategy="vote")
    v_arr = np.asarray(nib.load(c_vote["merged_mask_path"]).dataobj)
    expected_vote = ((a1 > 0).astype(int) + (a2 > 0).astype(int) + (a3 > 0).astype(int)) >= 2
    assert int(np.count_nonzero(v_arr == 1)) == int(np.count_nonzero(expected_vote))

    # 4) Verify all 3 MIC-DKFZ lung models are in models.json
    reg = json.loads((PROJECT_ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    ids = {m["id"] for m in reg["models"]}
    assert {"nnunet_lidc_nodules", "nnunet_msd_lung", "nnunet_nsclc_radiomics"}.issubset(ids)


def test_deterministic_clean_naming_skip_across_model_changes_and_defaults(tmp_path: Path):
    """
    Switching models/merge strategies in clean mode MUST:
      1) Skip existing `<case>.nii.gz` in O(1) when skip_existing=True (ZERO re-inference!)
      2) Overwrite `<case>.nii.gz` deterministically when overwrite (NEVER inventing `_85264d` / `_merged_union_xxxx`!)
      3) Step 3 HTML defaults match user's clinical default profile (single_nifti, union, nnunet, clean, skip, preview=off).
    """
    import shutil
    import time
    import urllib.request
    from unittest.mock import patch

    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert '<option value="single_nifti" selected>' in html
    assert '<option value="union" selected>' in html
    assert '<option value="off" selected>' in html
    assert 'id="chk-clean-mode" checked' in html
    assert 'id="chk-skip-existing" checked' in html

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from local_server import LocalWorkstationServer

    img_dir = tmp_path / "imagesTr"
    out_dir = tmp_path / "labelsTr"
    img_dir.mkdir()
    out_dir.mkdir()
    img1 = _make_nifti_with_dirty_header(img_dir / "LPCD101-image_0000.nii.gz", np.ones((8, 8, 8), dtype=np.float32))
    m_arr = np.zeros((8, 8, 8), dtype=np.uint8)
    m_arr[2:5, 2:5, 2:5] = 1
    fake_pred = tmp_path / "fake_pred.nii.gz"
    _make_nifti_with_dirty_header(fake_pred, m_arr)

    infer_calls = []

    def _fake_exec(**kwargs):
        infer_calls.append(kwargs["payload"]["task"])
        out_p = Path(kwargs["payload"]["output_dir"]) / "segmentation_multilabel.nii.gz"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(fake_pred.read_bytes())
        return ({"primary_mask_path": str(out_p), "label_map": {"1": {"key": "lung_nodules", "en": "lung_nodules", "zh": "肺结节"}}}, "local:mock")

    srv = LocalWorkstationServer(PROJECT_ROOT)
    base_url = srv.start().rstrip("/")

    def _post(p: str, b: dict):
        req = urllib.request.Request(base_url + p, data=json.dumps(b).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    def _get(p: str):
        with urllib.request.urlopen(base_url + p, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        cases = [{"id": "LPCD101-image", "name": img1.name, "path": str(img1), "kind": "volume"}]
        with patch("local_server.preflight_engine_runtime", return_value=("local_fallback", "local:mock")):
            with patch("local_server.execute_engine_job", side_effect=_fake_exec):
                # Run 1: single model -> writes LPCD101-image.nii.gz
                _post("/api/batch/start", {
                    "cases": cases,
                    "models": [{"id": "ts_lung_nodules", "engine": "totalsegmentator", "task": "lung_nodules", "params": {}}],
                    "organization": "per_case",
                    "naming_style": "nnunet",
                    "output_dir": str(out_dir),
                    "existing_policy": "skip",
                    "auto_download": False,
                    "clean_mode": True,
                })
                for _ in range(50):
                    b1 = _get("/api/batch/status")["batch"]
                    if b1.get("state") in ("completed", "failed"):
                        break
                    time.sleep(0.05)
                assert b1["state"] == "completed" and b1["succeeded"] == 1 and len(infer_calls) == 1
                assert sorted(p.name for p in out_dir.iterdir()) == ["LPCD101-image.nii.gz"]

                # Run 2: switch to 2 merged models + skip_existing=True -> MUST skip in O(1), ZERO new inference, ZERO hash filename!
                _post("/api/batch/start", {
                    "cases": cases,
                    "models": [
                        {"id": "ts_lung_nodules", "engine": "totalsegmentator", "task": "lung_nodules", "params": {}},
                        {"id": "nnunet_lidc_nodules", "engine": "custom_nnunet", "task": "237", "params": {}},
                    ],
                    "organization": "per_case",
                    "naming_style": "nnunet",
                    "merge_strategy": "union",
                    "output_dir": str(out_dir),
                    "existing_policy": "skip",
                    "auto_download": False,
                    "clean_mode": True,
                })
                for _ in range(50):
                    b2 = _get("/api/batch/status")["batch"]
                    if b2.get("state") in ("completed", "failed"):
                        break
                    time.sleep(0.05)
                assert b2["state"] == "completed" and b2["skipped"] == 1 and b2["succeeded"] == 0
                assert len(infer_calls) == 1, f"Should not have re-inferred: {infer_calls}"
                assert sorted(p.name for p in out_dir.iterdir()) == ["LPCD101-image.nii.gz"]

                # Run 3: overwrite with 2 merged models -> MUST overwrite LPCD101-image.nii.gz IN-PLACE (zero hash suffix!)
                _post("/api/batch/start", {
                    "cases": cases,
                    "models": [
                        {"id": "ts_lung_nodules", "engine": "totalsegmentator", "task": "lung_nodules", "params": {}},
                        {"id": "nnunet_lidc_nodules", "engine": "custom_nnunet", "task": "237", "params": {}},
                    ],
                    "organization": "per_case",
                    "naming_style": "nnunet",
                    "merge_strategy": "union",
                    "output_dir": str(out_dir),
                    "existing_policy": "overwrite",
                    "auto_download": False,
                    "clean_mode": True,
                })
                for _ in range(50):
                    b3 = _get("/api/batch/status")["batch"]
                    if b3.get("state") in ("completed", "failed"):
                        break
                    time.sleep(0.05)
                assert b3["state"] == "completed" and b3["succeeded"] == 1
                assert sorted(p.name for p in out_dir.iterdir()) == ["LPCD101-image.nii.gz"]
    finally:
        srv.stop()
        shutil.rmtree(out_dir, ignore_errors=True)

