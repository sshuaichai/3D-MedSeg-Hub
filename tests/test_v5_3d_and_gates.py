"""Regression tests for v5.0 Cinematic 3D pipeline, NN-upsample detector, affine preservation, and CT HU guard."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from label_composer import export_separate_class_masks
from vtk_renderer import (
    _build_studio_hdri_array,
    _clean_dust_cc,
    _detect_nn_upsample_factor,
    _export_scene_to_glb,
    classify_clinical_material,
)


def test_detect_nn_upsample_3mm_in_1mm_grid():
    # Create a smooth sphere on a 16x16x16 coarse grid, then repeat 3x3x3 via NN -> 48x48x48 @ 1mm
    zz, yy, xx = np.ogrid[:16, :16, :16]
    coarse = ((xx - 8) ** 2 + (yy - 8) ** 2 + (zz - 8) ** 2) <= 5.5 ** 2
    upsampled = np.repeat(np.repeat(np.repeat(coarse, 3, axis=0), 3, axis=1), 3, axis=2)
    collapsed, eff_sp, factors = _detect_nn_upsample_factor(upsampled, np.array([1.0, 1.0, 1.0]))
    assert factors == [3, 3, 3]
    assert np.allclose(eff_sp, [3.0, 3.0, 3.0])
    assert collapsed.shape == (16, 16, 16)


def test_detect_nn_upsample_leaves_native_hires_untouched():
    zz, yy, xx = np.ogrid[:32, :32, :32]
    native = ((xx - 16) ** 2 + (yy - 16) ** 2 + (zz - 16) ** 2) <= 10.2 ** 2
    collapsed, eff_sp, factors = _detect_nn_upsample_factor(native, np.array([1.0, 1.0, 1.0]))
    assert factors == [1, 1, 1]
    assert np.allclose(eff_sp, [1.0, 1.0, 1.0])
    assert collapsed.shape == native.shape


def test_dust_removal_keeps_large_and_drops_specks():
    arr = np.zeros((30, 30, 30), dtype=bool)
    arr[10:20, 10:20, 10:20] = True  # 1000 voxels = 1.0 cc @ 1mm
    arr[2, 2, 2:5] = True  # 3 voxels = 0.003 cc dust speck
    cleaned = _clean_dust_cc(arr, np.array([1.0, 1.0, 1.0]), min_cc=0.10)
    assert cleaned[15, 15, 15]
    assert not cleaned[2, 2, 2]


def test_label_composer_preserves_las_affine_orientation(tmp_path: Path):
    # Create an LAS mask (negative X spacing) and assert both full_mask and per-category match EXACT affine
    data = np.zeros((16, 16, 12), dtype=np.uint8)
    data[4:10, 4:10, 3:8] = 1  # spleen
    data[10:14, 4:8, 3:7] = 92  # rib_left_1
    data[10:14, 8:12, 3:7] = 93  # rib_left_2
    affine = np.array(
        [
            [-0.7, 0.0, 0.0, 100.0],
            [0.0, 0.7, 0.0, -90.0],
            [0.0, 0.0, 2.5, 10.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    hdr = nib.Nifti1Header()
    hdr.set_data_dtype(np.uint8)
    hdr.set_data_shape(data.shape)
    hdr.set_zooms((0.7, 0.7, 2.5))
    hdr.set_qform(affine, code=1)
    hdr.set_sform(affine, code=1)
    src = tmp_path / "src_las.nii.gz"
    nib.save(nib.Nifti1Image(data, affine, hdr), str(src))

    lm = {1: {"key": "spleen", "en": "spleen", "zh": "脾脏"}, 92: {"key": "rib_left_1", "en": "rib_left_1", "zh": "肋骨"}, 93: {"key": "rib_left_2", "en": "rib_left_2", "zh": "肋骨"}}
    res = export_separate_class_masks(src, tmp_path / "sep", label_map=lm, task_tag="t1", deidentify=True, case_prefix="c1")
    full_nii = nib.load(res["full_mask"])
    assert np.allclose(full_nii.affine, affine, atol=1e-5)
    for cls in res["classes"]:
        c_nii = nib.load(cls["path"])
        assert c_nii.shape == full_nii.shape
        assert np.allclose(c_nii.affine, affine, atol=1e-5)
        assert bytes(c_nii.header["descrip"]).rstrip(b"\x00") == b""
        assert bytes(c_nii.header["aux_file"]).rstrip(b"\x00") == b""


def test_hdri_and_material_palette():
    hdr = _build_studio_hdri_array(width=128, height=64)
    assert hdr.shape == (64, 128, 3)
    assert hdr.dtype == np.float32
    assert float(hdr.max()) > 2.0  # Key softbox peak radiance
    mk, spec = classify_clinical_material("colon")
    assert mk == "bowel" and spec.opacity_for("cinematic") <= 0.16
    mk2, spec2 = classify_clinical_material("enhancing_tumor")
    assert mk2 == "enhance" and spec2.emissive_gain > 0.0


def test_glb_export_header_and_clearcoat():
    import pyvista as pv

    sp = pv.Sphere(radius=20.0, theta_resolution=16, phi_resolution=16).compute_normals(inplace=False)
    _mk, spec = classify_clinical_material("liver")
    glb = _export_scene_to_glb([(5, "liver", "liver", sp, spec, 0.85)], np.zeros(3, dtype=np.float32), 40.0)
    magic, version, total_len = struct.unpack("<III", glb[:12])
    assert magic == 0x46546C67 and version == 2 and total_len == len(glb)
    jlen, jtype = struct.unpack("<II", glb[12:20])
    assert jtype == 0x4E4F534A
    doc = json.loads(glb[20 : 20 + jlen].decode("utf-8"))
    assert "KHR_materials_clearcoat" in doc.get("extensionsUsed", [])
    assert doc["materials"][0]["alphaMode"] == "BLEND"
    assert doc["materials"][0]["extras"]["base_opacity"] == pytest.approx(0.85)


def test_flat_modality_catalog_and_overlap_ranking():
    from label_registry import LabelRegistry, canonical_anatomy_key, get_model_benchmark

    assert canonical_anatomy_key("right_kidney") == "kidney_right"
    assert canonical_anatomy_key("kidney_right") == "kidney_right"
    assert canonical_anatomy_key("liver_parenchyma") == "liver"
    assert canonical_anatomy_key("necrotic_tumor_core") == canonical_anatomy_key("ncr")

    reg = json.loads((ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    models = reg["models"]
    lreg = LabelRegistry(ROOT)
    for mod in ("ct", "mri", "us"):
        cat = lreg.build_modality_catalog(models, mod)
        assert cat["total_models"] > 0
        assert cat["total_labels"] > 0
        assert len(cat["families"]) >= 1

    # Verify MONAI Spleen (0.961) outranks TotalSegmentator v2 (0.943) when both installed
    by_id = {m["id"]: dict(m, installed=True) for m in models}
    assert get_model_benchmark(by_id["monai_spleen_ct"])["rank_score"] > get_model_benchmark(by_id["ts_total"])["rank_score"]
    assert get_model_benchmark(by_id["ts_total"])["rank_score"] > get_model_benchmark(by_id["monai_wholebody_ct"])["rank_score"]


def test_multi_example_public_gallery_and_materials():
    from local_server import _list_public_demos
    from vtk_renderer import classify_clinical_material
    from engines.ultrasound_onnx_engine import US_TASK_SPECS

    demos = _list_public_demos(ROOT / "sample_cases")
    assert len(demos) >= 12
    by_mod = {"ct": [], "mri": [], "us": []}
    for d in demos:
        by_mod.setdefault(d["modality"], []).append(d)
        assert d["structures_count"] >= 1
        assert d["preview_url"].startswith("/assets/")
        rel = d["preview_url"].lstrip("/")
        assert (ROOT / "frontend" / rel).is_file(), f"Missing frontend preview {rel}"

    # Verify exact 18 curated high-quality public clinical examples (7 CT / 4 MRI / 7 US)
    expected_ids = {
        "ct_thorax_ribfrac", "ct_abdomen_pelvis", "ct_liver_segments", "ct_liver_vessels",
        "ct_lung_vessels", "ct_kits23_renal", "ct_synapse_abdomen",
        "mri_brats_4seq", "mri_amos_abdomen", "mri_vertebrae_mr", "mri_acdc_cardiac",
        "us_busi_benign", "us_busi_malignant", "us_busi_hf_onnx",
        "us_camus_cardiac", "us_camus_2ch_cardiac", "us_camus_gt3", "us_echonet_lv",
    }
    found_ids = {d["demo_id"] for d in demos}
    assert expected_ids.issubset(found_ids), f"Missing demo IDs: {expected_ids - found_ids}"
    assert "ct_btcv_swin_unetr" not in found_ids and "mri_whole_brain_133" not in found_ids
    assert len(by_mod["ct"]) == 7
    assert len(by_mod["mri"]) == 4
    assert len(by_mod["us"]) == 7

    # Verify surgical-atlas distinct materials for Couinaud segments, renal tumor/cyst, cardiac chambers
    seg_hexes = {classify_clinical_material(f"liver_segment_{i}")[1].hex_color for i in range(1, 9)}
    assert len(seg_hexes) == 8
    assert classify_clinical_material("kidney_tumor")[0] == "renal_tumor"
    assert classify_clinical_material("kidney_cyst")[0] == "cyst"
    assert classify_clinical_material("right_ventricle")[0] == "cardiac_rv"
    assert classify_clinical_material("myocardium")[0] == "cardiac_myo"
    assert classify_clinical_material("left_ventricle")[0] == "cardiac_lv"
    assert US_TASK_SPECS["us_echonet"].get("norm") == "imagenet"


def test_non_hu_ct_zscore_mri_windowing_and_security_gates():
    import io
    import urllib.error
    import urllib.request
    from PIL import Image
    from windowing import compute_modality_windowing
    from download_utils import build_candidate_urls, is_forbidden_model
    from local_server import LocalWorkstationServer

    # 1. Normalized [0, 1] CT must NOT receive HU WL=40/WW=400!
    norm_ct = np.linspace(0.0, 1.0, 4096, dtype=np.float32).reshape(16, 16, 16)
    w_ct = compute_modality_windowing(norm_ct, "CT")
    assert w_ct["hu_verified"] is False
    assert w_ct["intensity_units"] == "normalized"
    assert w_ct["wl_center"] == pytest.approx(0.5)
    assert w_ct["wl_width"] == pytest.approx(1.0)

    # 2. Z-score MRI must retain negative anatomical voxels
    z_mr = np.linspace(-1.2, 3.0, 4096, dtype=np.float32).reshape(16, 16, 16)
    w_mr = compute_modality_windowing(z_mr, "MR")
    assert w_mr["intensity_units"] == "zscore"
    assert w_mr["wl_center"] < 1.3
    assert 3.0 <= w_mr["wl_width"] <= 4.3

    # 3. Private ribfrac_rib_fracture must be excluded everywhere
    assert is_forbidden_model({"id": "ribfrac_rib_fracture"})
    assert is_forbidden_model({"id": "x", "expected_folder": "Dataset1373_RFv1"})
    reg = json.loads((ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    assert all(not is_forbidden_model(m) for m in reg["models"])

    # 4. Mirror fallback URLs for GitHub & HuggingFace
    gh_urls = build_candidate_urls("https://github.com/a/b/releases/download/v1/x.zip")
    assert any("gh-proxy.com" in u for u in gh_urls)
    hf_urls = build_candidate_urls("https://huggingface.co/a/b/resolve/main/m.onnx")
    assert any("hf-mirror.com" in u for u in hf_urls)

    # 5. Live server: Synapse CT crisp grayscale contrast + 400/403/422 gates
    srv = LocalWorkstationServer(ROOT)
    base = srv.start().rstrip("/")
    try:
        req_syn = urllib.request.Request(
            f"{base}/api/load-demo",
            data=json.dumps({"demo_id": "ct_synapse_abdomen"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_syn, timeout=15) as r:
            syn_res = json.loads(r.read().decode())
        assert syn_res["image"]["hu_verified"] is False
        assert syn_res["image"]["wl_width"] <= 1.01
        wl, ww = syn_res["image"]["wl_center"], syn_res["image"]["wl_width"]
        with urllib.request.urlopen(f"{base}/api/slice?plane=axial&idx=58&wl={wl}&ww={ww}&alpha=0", timeout=10) as r:
            im = np.asarray(Image.open(io.BytesIO(r.read())).convert("L"), dtype=np.float32)
        assert float(im.std()) > 25.0, f"Synapse CT slice rendered flat! std={im.std():.2f}"

        # Malformed slice query -> 400
        with pytest.raises(urllib.error.HTTPError) as e400:
            urllib.request.urlopen(f"{base}/api/slice?plane=axial&ww=notanumber", timeout=5)
        assert e400.value.code == 400

        # Untrusted cross-origin POST -> 403
        req_evil = urllib.request.Request(
            f"{base}/api/models/sync",
            data=b"{}",
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
        )
        with pytest.raises(urllib.error.HTTPError) as e403:
            urllib.request.urlopen(req_evil, timeout=5)
        assert e403.value.code == 403

        # Community slot without download_url -> 422
        req_comm = urllib.request.Request(
            f"{base}/api/models/download",
            data=json.dumps({"model_id": "lnq2023_mediastinal_lymph_nodes"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as e422:
            urllib.request.urlopen(req_comm, timeout=5)
        assert e422.value.code == 422

        # Verify 3D cinematic plane cine-sweep player controls (1x / 1.5x / 2x & Axial/Coronal/Sagittal)
        html_src = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        for token in (
            'id="btn-3d-cine"',
            'id="btn-cine-axial"',
            'id="btn-cine-coronal"',
            'id="btn-cine-sagittal"',
            'id="btn-cine-toggle"',
            'data-cine-speed="1"',
            'data-cine-speed="1.5"',
            'data-cine-speed="2"',
            'data-cine-axis="axial"',
            'data-cine-axis="coronal"',
            'data-cine-axis="sagittal"',
            'id="chk-cine-loop"',
        ):
            assert token in html_src, f"Missing 3D cine control: {token}"

        # Download status endpoint -> 200 snapshot
        with urllib.request.urlopen(f"{base}/api/models/download/status", timeout=5) as r:
            ds = json.loads(r.read().decode())
        assert "download" in ds and ds["download"]["state"] == "idle"

        # Verify MONAI 133-structure Brain MRI Parcellation model is registered, installed & exposes 132 labels
        with urllib.request.urlopen(f"{base}/api/label-catalog?modality=mri", timeout=10) as r:
            mri_cat = json.loads(r.read().decode())
        all_mri_models = [m for fam in mri_cat["families"] for m in fam["models"]]
        brain_m = next((m for m in all_mri_models if m["id"] == "monai_whole_brain_mri"), None)
        assert brain_m is not None, "monai_whole_brain_mri missing from MRI catalog"
        assert brain_m["installed"] is True, "monai_whole_brain_mri weights not installed"
        assert len(brain_m["labels"]) >= 130, f"Expected >=130 brain labels, got {len(brain_m['labels'])}"
    finally:
        srv.stop()
