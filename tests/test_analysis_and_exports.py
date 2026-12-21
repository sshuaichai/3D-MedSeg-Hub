from __future__ import annotations

import json
import struct
from pathlib import Path

import nibabel as nib
import numpy as np
import openpyxl


def _create_synthetic_ct_case(tmp_dir: Path):
    """Create a realistic synthetic 3D CT volume + multi-organ mask."""
    shape = (48, 48, 40)
    affine = np.diag([2.0, 2.0, 2.5, 1.0])
    img = np.full(shape, -1000.0, dtype=np.float32)  # air background
    mask = np.zeros(shape, dtype=np.uint16)

    # Label 1: spleen (55 HU)
    mask[8:16, 10:18, 12:20] = 1
    img[8:16, 10:18, 12:20] = 55.0

    # Label 5: liver (40 HU -> L-S = -15 HU, triggers steatosis hint!)
    mask[22:34, 12:24, 12:22] = 5
    img[22:34, 12:24, 12:22] = 40.0

    # Label 2: kidney_right & Label 3: kidney_left (asymmetric sizes)
    mask[10:15, 22:27, 8:14] = 2
    img[10:15, 22:27, 8:14] = 32.0
    mask[30:37, 22:27, 8:14] = 3
    img[30:37, 22:27, 8:14] = 34.0

    # Label 10: lung_upper_lobe_left (half emphysema < -950 HU)
    mask[8:16, 28:36, 24:32] = 10
    img[8:12, 28:36, 24:32] = -975.0
    img[12:16, 28:36, 24:32] = -820.0

    # Label 13: lung_upper_lobe_right (-840 HU)
    mask[28:36, 28:36, 24:32] = 13
    img[28:36, 28:36, 24:32] = -840.0

    # Label 18: vertebrae_L1 (160 HU)
    mask[20:26, 30:36, 6:12] = 18
    img[20:26, 30:36, 6:12] = 160.0

    label_map = {
        1: {"key": "spleen", "en": "spleen", "zh": "脾脏"},
        2: {"key": "kidney_right", "en": "kidney_right", "zh": "右肾"},
        3: {"key": "kidney_left", "en": "kidney_left", "zh": "左肾"},
        5: {"key": "liver", "en": "liver", "zh": "肝脏"},
        10: {"key": "lung_upper_lobe_left", "en": "lung_upper_lobe_left", "zh": "左肺上叶"},
        13: {"key": "lung_upper_lobe_right", "en": "lung_upper_lobe_right", "zh": "右肺上叶"},
        18: {"key": "vertebrae_L1", "en": "vertebrae_L1", "zh": "腰椎 L1"},
    }

    img_p = tmp_dir / "synth_ct.nii.gz"
    msk_p = tmp_dir / "synth_mask.nii.gz"
    nib.save(nib.Nifti1Image(img, affine), str(img_p))
    msk_nii = nib.Nifti1Image(mask, affine)
    msk_nii.set_data_dtype(np.uint16)
    nib.save(msk_nii, str(msk_p))
    return img_p, msk_p, label_map


def test_3d_morphometry_biomarkers_and_all_exports(tmp_path: Path):
    from analysis import (
        compute_clinical_biomarkers,
        compute_mask_statistics,
        export_statistics_to_csv,
        export_statistics_to_excel,
        export_statistics_to_json,
    )
    from image_io import load_or_convert_to_nifti
    from mesh_export import export_binary_masks, export_mask_to_meshes
    from report_generator import generate_html_report, label_ids_to_lut_indices

    # Verify uint16 LUT fix (label 255 must NOT map to 0!)
    assert int(label_ids_to_lut_indices(np.array([0, 1, 255, 256], dtype=np.uint16))[2]) != 0

    img_p, msk_p, label_map = _create_synthetic_ct_case(tmp_path)

    # Image I/O auto-detection
    out_p, io_meta = load_or_convert_to_nifti(img_p, tmp_path / "conv.nii.gz")
    assert out_p == img_p.resolve()
    assert io_meta["modality"] == "CT"
    assert io_meta["recommended_preset_id"] == "radiology_whole_body_ct"

    # 3D Morphometry
    rows = compute_mask_statistics(img_p, msk_p, label_names=label_map, modality="CT")
    assert len(rows) == 7
    by_key = {r["structure_key"]: r for r in rows}

    # Spleen: 8*8*8 = 512 voxels, each voxel 2*2*2.5 = 10 mm3 -> 5.12 mL
    assert abs(by_key["spleen"]["volume_ml"] - 5.12) < 0.01
    assert by_key["spleen"]["surface_area_cm2"] > 0
    assert by_key["spleen"]["sphericity"] is not None
    assert by_key["spleen"]["components_count"] == 1
    assert by_key["spleen"]["mean_intensity"] == 55.0
    assert by_key["liver"]["structure_name_zh"] == "肝脏"

    # Clinical derived biomarkers
    bio = compute_clinical_biomarkers(rows, img_p, msk_p, modality="CT")
    assert bio["hepatic"]["liver_minus_spleen_hu"] == -15.0
    assert "脂肪肝" in bio["hepatic"]["steatosis_hint"]
    assert abs(bio["pulmonary"]["laa_950_pct"] - 25.0) < 0.5  # half of left lung = 25% of total lung
    assert len(bio["symmetry"]) >= 2
    assert any(v["structure_key"] == "vertebrae_L1" and v["mean_hu"] == 160.0 for v in bio["vertebrae_hu"])

    # Excel 4-sheet export
    xlsx_p = export_statistics_to_excel(rows, tmp_path / "stats.xlsx", meta={"case": "synth"}, biomarkers=bio)
    wb = openpyxl.load_workbook(xlsx_p)
    assert wb.sheetnames == ["临床概览与衍生指标", "3D器官定量统计", "双侧对称性分析", "运行参数与模型溯源"]

    # CSV & JSON
    csv_p = export_statistics_to_csv(rows, tmp_path / "stats.csv")
    json_p = export_statistics_to_json(rows, tmp_path / "stats.json", biomarkers=bio, meta={"case": "synth"})
    assert csv_p.stat().st_size > 100
    assert json.loads(json_p.read_text(encoding="utf-8"))["biomarkers"]["hepatic"]["liver_minus_spleen_hu"] == -15.0

    # STL / OBJ 3D meshes
    mesh_manifest = export_mask_to_meshes(msk_p, tmp_path, label_map=label_map, formats=("stl", "obj"))
    assert mesh_manifest["count"] == 7
    merged_stl = Path(mesh_manifest["merged_files"]["stl"])
    assert merged_stl.exists()
    with open(merged_stl, "rb") as f:
        header = f.read(80)
        tri_count = struct.unpack("<I", f.read(4))[0]
    assert len(header) == 80 and tri_count > 100

    # Individual binary masks
    bins = export_binary_masks(msk_p, tmp_path, label_map=label_map)
    assert len(bins) == 7

    # Self-contained HTML report
    html_p = generate_html_report(
        tmp_path / "clinical_report.html",
        img_p,
        msk_p,
        rows,
        bio,
        {"病例": "synth_ct.nii.gz", "clinical_disclaimer": "仅供科研参考"},
    )
    html_txt = html_p.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_txt
    assert "肝脏" in html_txt
    assert "LAA-950%" in html_txt


def test_hu_guard_disables_uncalibrated_biomarkers(tmp_path: Path):
    from analysis import compute_clinical_biomarkers, compute_mask_statistics

    img_p, msk_p, label_map = _create_synthetic_ct_case(tmp_path)
    rows = compute_mask_statistics(img_p, msk_p, label_names=label_map, modality="CT")
    bio = compute_clinical_biomarkers(rows, img_p, msk_p, modality="CT", hu_verified=False)
    assert bio["hu_verified"] is False
    assert "laa_950_pct" not in bio["pulmonary"]
    assert "liver_minus_spleen_hu" not in bio["hepatic"]
    assert bio["vertebrae_hu"] == []
    assert any("HU" in n for n in bio["notes"])


def test_cads_submasks_preserve_overlapping_stats(tmp_path: Path):
    from analysis import compute_mask_statistics
    from engines.cads_engine import CADSEngine

    project_root = Path(__file__).resolve().parent.parent
    eng = CADSEngine(weights_dir=tmp_path / "cads_w", project_root=project_root)
    shape = (20, 20, 20)
    affine = np.eye(4)
    img_p = tmp_path / "ov_img.nii.gz"
    nib.save(nib.Nifti1Image(np.full(shape, 50.0, dtype=np.float32), affine), str(img_p))

    # Intentionally overlap [4:10, 4:10, 4:10] (216 voxels) in both Task 551 (liver=5) and Task 552 (vertebrae_L1=5)
    m551 = np.zeros(shape, dtype=np.uint8)
    m551[4:10, 4:10, 4:10] = 5
    p551 = tmp_path / "ov_551.nii.gz"
    nib.save(nib.Nifti1Image(m551, affine), str(p551))

    m552 = np.zeros(shape, dtype=np.uint8)
    m552[4:10, 4:10, 4:10] = 5
    p552 = tmp_path / "ov_552.nii.gz"
    nib.save(nib.Nifti1Image(m552, affine), str(p552))

    fused_p, gmap, sub_masks, warnings = eng.fuse_cads_masks(img_p, {551: p551, 552: p552}, tmp_path / "ov_fused.nii.gz")
    assert any("重叠" in w for w in warnings)

    # With sub_masks passed, BOTH liver AND vertebrae_L1 MUST retain exact 216 voxels!
    rows = compute_mask_statistics(img_p, fused_p, label_names=gmap, sub_masks=sub_masks, compute_surface=False)
    by_key = {r["structure_key"]: r for r in rows}
    assert by_key["liver"]["voxel_count"] == 216
    assert by_key["vertebrae_L1"]["voxel_count"] == 216
