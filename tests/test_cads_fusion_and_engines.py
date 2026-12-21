from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_totalseg_checks_all_5_submodels(tmp_path: Path):
    from engines.totalsegmentator_engine import TotalSegmentatorEngine

    eng = TotalSegmentatorEngine(weights_dir=tmp_path / "ts", project_root=PROJECT_ROOT)
    entry = {
        "id": "ts_total",
        "task_id": 291,
        "required_task_ids": [291, 292, 293, 294, 295],
        "expected_folder": "Dataset291_TotalSegmentator_part1_organs_1559subj",
    }

    # Only 291 present -> must be False!
    d291 = eng.weights_dir / "Dataset291_TotalSegmentator_part1_organs_1559subj"
    d291.mkdir(parents=True)
    (d291 / "plans.json").write_text("{}")
    assert eng.check_model_installed(entry) is False

    # All 291..295 present -> True!
    for tid in (292, 293, 294, 295):
        d = eng.weights_dir / f"Dataset{tid}_part"
        d.mkdir(parents=True)
        (d / "plans.json").write_text("{}")
    assert eng.check_model_installed(entry) is True


def test_cads_multitask_uint16_fusion(tmp_path: Path):
    from engines.cads_engine import CADSEngine

    eng = CADSEngine(weights_dir=tmp_path / "cads", project_root=PROJECT_ROOT)
    shape = (20, 20, 20)
    affine = np.eye(4)
    ref_p = tmp_path / "ref.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine), str(ref_p))

    m551 = np.zeros(shape, dtype=np.uint8)
    m551[2:6, 2:6, 2:6] = 1  # spleen
    m551[8:12, 8:12, 8:12] = 5  # liver
    p551 = tmp_path / "m551.nii.gz"
    nib.save(nib.Nifti1Image(m551, affine), str(p551))

    m552 = np.zeros(shape, dtype=np.uint8)
    m552[14:18, 14:18, 14:18] = 5  # vertebrae_L1 (different local ID meaning!)
    p552 = tmp_path / "m552.nii.gz"
    nib.save(nib.Nifti1Image(m552, affine), str(p552))

    fused_p, gmap, sub_masks, warnings = eng.fuse_cads_masks(
        ref_p, {551: p551, 552: p552}, tmp_path / "fused.nii.gz"
    )
    assert fused_p.exists()
    assert "551" in sub_masks and "552" in sub_masks
    arr = np.asarray(nib.load(str(fused_p)).dataobj)
    assert arr.dtype == np.uint16
    uniq = {int(x) for x in np.unique(arr) if int(x) > 0}
    assert len(uniq) == 3  # spleen, liver, vertebrae_L1 mapped to 3 DISTINCT global IDs!
    assert all(uid in gmap for uid in uniq)


def test_nnunet_isolated_single_file_staging(tmp_path: Path):
    from engines.nnunet_generic_engine import GenericNNUNetEngine

    eng = GenericNNUNetEngine(weights_dir=tmp_path / "nnu", project_root=PROJECT_ROOT)
    # Create sibling file that must NOT be passed to nnU-Net
    sibling = tmp_path / "do_not_process.nii.gz"
    target = tmp_path / "my_scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.float32), np.eye(4)), str(sibling))
    nib.save(nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.float32), np.eye(4)), str(target))

    seen_files = []

    from types import SimpleNamespace

    def _fake_run(cmd, **kwargs):
        in_dir = Path(cmd[cmd.index("-i") + 1])
        out_dir = Path(cmd[cmd.index("-o") + 1])
        seen_files.extend([p.name for p in in_dir.iterdir()])
        nib.save(nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.uint8), np.eye(4)), str(out_dir / "case.nii.gz"))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with patch("engines.nnunet_generic_engine.subprocess.run", side_effect=_fake_run):
        res = eng.run_inference(target, tmp_path / "out", task="501", params={"device": "cpu"})

    assert seen_files == ["case_0000.nii.gz"]
    assert Path(res.primary_mask_path).exists()


def test_monai_engine_install_check(tmp_path: Path):
    from engines.monai_engine import MONAIEngine

    eng = MONAIEngine(weights_dir=tmp_path / "monai", project_root=PROJECT_ROOT)
    entry = {"id": "monai_spleen_ct", "task": "spleen_ct_segmentation", "expected_folder": "spleen_ct_segmentation"}
    assert eng.check_model_installed(entry) is False
    bdir = eng.weights_dir / "spleen_ct_segmentation"
    (bdir / "configs").mkdir(parents=True)
    (bdir / "models").mkdir(parents=True)
    (bdir / "configs" / "inference.json").write_text("{}")
    assert eng.check_model_installed(entry) is False
    (bdir / "models" / "model.pt").write_bytes(b"fake")
    assert eng.check_model_installed(entry) is True


def test_weight_manager_zip_slip_and_segpkg_roundtrip(tmp_path: Path):
    from engines import CADSEngine, GenericNNUNetEngine, MONAIEngine, TotalSegmentatorEngine
    from engines.base import safe_extract_zip, verify_file_sha256
    from weight_manager import WeightManager

    # 1. Zip-Slip protection (relative traversal + Windows drive prefix + absolute path)
    for bad_member in ("../escape.txt", "C:/Windows/bad.txt", "/etc/passwd"):
        evil_zip = tmp_path / f"evil_{abs(hash(bad_member))}.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr(bad_member, "boom")
        with pytest.raises(ValueError, match="Zip-Slip"):
            safe_extract_zip(evil_zip, tmp_path / "safe_dest")

    # 2. SHA-256 verification
    sample = tmp_path / "a.bin"
    sample.write_bytes(b"medseg")
    digest = hashlib.sha256(b"medseg").hexdigest()
    assert verify_file_sha256(sample, digest) is True
    assert verify_file_sha256(sample, "0" * 64) is False

    # 3. Export + auto-detect import .segpkg.zip roundtrip
    cfg = json.loads((PROJECT_ROOT / "config" / "app_config.json").read_text(encoding="utf-8"))
    cfg["paths"]["weights_root"] = str(tmp_path / "weights")
    cfg["paths"]["offline_packages_root"] = str(tmp_path / "offline")
    engines = {
        "totalsegmentator": TotalSegmentatorEngine(tmp_path / "weights" / "ts", project_root=PROJECT_ROOT),
        "cads": CADSEngine(tmp_path / "weights" / "cads", project_root=PROJECT_ROOT),
        "monai": MONAIEngine(tmp_path / "weights" / "monai", project_root=PROJECT_ROOT),
        "custom_nnunet": GenericNNUNetEngine(tmp_path / "weights" / "nnu", project_root=PROJECT_ROOT),
    }
    wm = WeightManager(PROJECT_ROOT, cfg, engines)
    ds_dir = engines["cads"].weights_dir / "Dataset551_Totalseg251"
    ds_dir.mkdir(parents=True)
    (ds_dir / "checkpoint.pth").write_bytes(b"weights-data")

    pkg = wm.export_offline_package("cads_551")
    assert pkg.exists()
    assert pkg.with_suffix(pkg.suffix + ".sha256").exists()

    # Delete and re-import with engine_id=None (auto-detect via segpkg_manifest.json!)
    import shutil

    shutil.rmtree(ds_dir)
    assert not ds_dir.exists()
    imp = wm.import_offline_package(pkg, engine_id=None)
    assert imp["engine"] == "cads"
    assert imp["model_id"] == "cads_551"
    assert (ds_dir / "checkpoint.pth").exists()
