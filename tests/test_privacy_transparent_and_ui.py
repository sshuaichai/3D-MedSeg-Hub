from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_expanded_model_catalog_v3():
    reg = json.loads((PROJECT_ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    assert reg["schema_version"] == "3.2"
    ids = {m["id"] for m in reg["models"]}
    by_id = {m["id"]: m for m in reg["models"]}
    # TotalSegmentator v3 deduplication: single flagship ts_total (v3), no redundant v2/fast/fastest duplicates
    assert by_id["ts_total"]["task"] == "total_v3"
    assert by_id["ts_total"]["version"] == "3.0.0"
    for dup_id in ("ts_total_fast", "ts_total_fastest", "ts_total_v3", "ts_total_v3_fast", "ts_total_mr_fast", "ts_body_6mm"):
        assert dup_id not in ids, f"Redundant TotalSegmentator duplicate should be consolidated: {dup_id}"
    for required in (
        "ts_total",
        "ts_total_mr",
        "kits23_kidney_tumor",
        "lnq2023_mediastinal_lymph_nodes",
        "ct_thoracoabdominal_lymph_nodes",
        "ts_lung_nodules",
        "ts_liver_vessels",
        "monai_pancreas_ct",
        "monai_prostate_mri",
        "monai_btcv_swin_unetr",
        "monai_pediatric_abdomen_ct",
        "moose_clin_ct_organs",
        "monai_wholebody_ct",
        "monai_spleen_ct",
        "nnunet_synapse_180",
        "nnunet_brats2020_368",
        "amos22_abdomen_ct_mr",
        "monai_brats_mri",
        "cads_551",
        "us_camus_cardiac",
        "us_echonet_dynamic",
        "us_busi_breast",
        "us_laborview_obstetric",
        "us_camus_nnunet_echogains",
        "us_ultrasam_fetal_abdomen",
        "us_medsam2_heart",
    ):
        assert required in ids, f"Missing expected public model: {required}"
    assert "ribfrac_rib_fracture" not in ids, "Private ribfrac_rib_fracture must stay excluded"
    # Zero vague placeholder metrics/training descriptions across the entire catalog
    for m in reg["models"]:
        for k in ("training_data", "validation_data", "metrics", "training_log"):
            val = str(m.get(k) or "").strip()
            assert val and "参见上游论文基准" not in val and "参见上游项目说明" not in val, f"Placeholder in {m['id']}.{k}: {val}"


def test_deidentified_nifti_transparent_png_and_blender_script(tmp_path: Path):
    from mesh_export import export_mask_to_meshes
    from privacy_export import (
        compute_dir_sha256_manifest,
        export_transparent_overlay_pngs,
        save_deidentified_nifti_mask,
        verify_no_phi_leak,
    )

    src_dir = tmp_path / "src_dcm"
    src_dir.mkdir()
    fake_dcm = src_dir / "img.dcm"
    fake_dcm.write_bytes(b"ORIGINAL_READONLY_BYTES")
    h_before = compute_dir_sha256_manifest(src_dir, exts=(".dcm",))

    # Create a mask with planted PHI in descrip/aux_file
    arr = np.zeros((24, 24, 20), dtype=np.uint16)
    arr[6:14, 6:14, 5:13] = 5
    hdr = nib.Nifti1Header()
    hdr["descrip"] = b"SECRET_PATIENT_NAME_999"
    hdr["aux_file"] = b"SECRET_HOSPITAL_XYZ"
    raw_mask = tmp_path / "raw_mask.nii.gz"
    nib.save(nib.Nifti1Image(arr, np.diag([2.0, 2.0, 2.0, 1.0]), header=hdr), str(raw_mask))

    # Save de-identified mask
    deid_p = tmp_path / "deid.nii.gz"
    d_info = save_deidentified_nifti_mask(raw_mask, deid_p)
    assert d_info["descrip_empty"] is True
    assert d_info["extensions_count"] == 0
    reloaded = nib.load(str(deid_p))
    assert reloaded.header["descrip"].tobytes().strip(b"\x00") == b""
    assert reloaded.header["aux_file"].tobytes().strip(b"\x00") == b""

    # Export transparent RGBA PNGs
    trans = export_transparent_overlay_pngs(deid_p, tmp_path / "trans")
    for pname, fp in trans["files"].items():
        im = Image.open(fp)
        assert im.mode == "RGBA"
        rgba = np.array(im)
        assert trans["stats"][pname]["bg_alpha_max"] == 0
        assert trans["stats"][pname]["fg_pixels"] > 0
        # Confirm at least corner pixel (0,0) is completely transparent
        assert tuple(int(v) for v in rgba[0, 0]) == (0, 0, 0, 0)

    # Export STL + Blender script
    mm = export_mask_to_meshes(deid_p, tmp_path, label_map={5: {"key": "liver", "en": "liver", "zh": "肝脏"}}, formats=("stl",))
    bscript = Path(mm["blender_script"])
    assert bscript.exists()
    assert "CYCLES" in bscript.read_text(encoding="utf-8")

    # Verify zero PHI leak & untouched source
    phi = verify_no_phi_leak([deid_p, Path(mm["merged_files"]["stl"]), *trans["files"].values()], ["SECRET_PATIENT_NAME_999", "SECRET_HOSPITAL_XYZ"])
    assert phi["clean"] is True
    h_after = compute_dir_sha256_manifest(src_dir, exts=(".dcm",))
    assert h_before == h_after


def test_local_server_bootstrap_assets_and_transparent_slice(tmp_path: Path):
    from local_server import LocalWorkstationServer

    srv = LocalWorkstationServer(PROJECT_ROOT)
    url = srv.start()
    try:
        with urllib.request.urlopen(url + "api/bootstrap", timeout=10) as r:
            boot = json.loads(r.read().decode("utf-8"))
        assert len(boot["models"]) >= 25
        assert len(boot["categories"]) >= 8

        for asset in ("index.html", "css/tokens.css", "css/app.css", "js/app.js", "js/viewer.js", "js/viewer3d.js", "js/models.js", "assets/icon.png", "assets/hero_3d.png"):
            with urllib.request.urlopen(url + asset, timeout=10) as r:
                assert r.status == 200, asset

        # Test transparent mask_only slice endpoint with synthetic volume + mask
        img_p = tmp_path / "t_img.nii.gz"
        msk_p = tmp_path / "t_msk.nii.gz"
        nib.save(nib.Nifti1Image(np.full((16, 16, 16), -400.0, dtype=np.float32), np.eye(4)), str(img_p))
        m = np.zeros((16, 16, 16), dtype=np.uint8)
        m[4:10, 4:10, 4:10] = 5
        nib.save(nib.Nifti1Image(m, np.eye(4)), str(msk_p))
        srv.state.load_image(img_p)
        srv.state.load_mask(msk_p, label_map={5: {"key": "liver", "en": "liver", "zh": "肝脏"}})

        with urllib.request.urlopen(url + "api/slice?plane=axial&idx=6&mask_only=1", timeout=10) as r:
            raw_png = r.read()
        import io

        im = Image.open(io.BytesIO(raw_png))
        assert im.mode == "RGBA"
        assert int(np.array(im)[0, 0, 3]) == 0

        with urllib.request.urlopen(url + "api/3d-preview?az=30&el=15&material=glass", timeout=10) as r:
            assert r.status == 200 and len(r.read()) > 100
    finally:
        srv.stop()
