"""
Stage & run real public multi-modality examples directly into assets/public_samples/
and sample_cases/demo_*_manifest.json (zero fake data; source nnUNet_raw strictly read-only).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import nibabel as nib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PUB = ROOT / "assets" / "public_samples"
FE_PUB = ROOT / "frontend" / "assets" / "public_samples"
SAMPLES = ROOT / "sample_cases"
RAW = Path(os.environ.get("MEDSEG_NNUNET_RAW", str(ROOT / "cache" / "nnUNet_raw")))

sys.path.insert(0, str(ROOT / "backend"))
from label_registry import LabelRegistry
from privacy_export import save_deidentified_nifti_mask
from report_generator import LABEL_LUT, label_ids_to_lut_indices
from analysis import compute_clinical_biomarkers, compute_mask_statistics
from windowing import compute_modality_windowing


def _save_clean_volume(src_path: Path, dst_path: Path, transpose_zyx: bool = False) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    nii = nib.as_closest_canonical(nib.load(str(src_path)))
    data = np.asarray(nii.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    aff = nii.affine.copy()
    if transpose_zyx and data.shape[0] < 64 and data.shape[1] >= 128 and data.shape[2] >= 128:
        # Convert (Z, Y, X) -> (X, Y, Z) with proper diagonal spacing
        sp_raw = np.linalg.norm(aff[:3, :3], axis=0)
        data = np.transpose(data, (2, 1, 0))
        aff = np.diag([float(sp_raw[2]), float(sp_raw[1]), float(sp_raw[0]), 1.0])
    hdr = nib.Nifti1Header()
    hdr.set_data_shape(data.shape)
    hdr.set_data_dtype(np.float32)
    zooms = tuple(float(x) for x in np.linalg.norm(aff[:3, :3], axis=0))
    hdr.set_zooms(zooms)
    hdr.set_xyzt_units(xyz="mm")
    hdr.set_qform(aff, code=1)
    hdr.set_sform(aff, code=1)
    hdr["descrip"] = b""
    hdr["aux_file"] = b""
    hdr["db_name"] = b""
    hdr["intent_name"] = b""
    hdr.extensions.clear()
    nib.save(nib.Nifti1Image(data, aff, header=hdr), str(dst_path))
    return dst_path


def _save_clean_mask_canonical(src_path: Path, dst_path: Path, transpose_zyx: bool = False) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    nii = nib.as_closest_canonical(nib.load(str(src_path)))
    data = np.rint(np.asarray(nii.dataobj)).astype(np.uint16)
    if data.ndim == 4:
        data = data[..., 0]
    aff = nii.affine.copy()
    if transpose_zyx and data.shape[0] < 64 and data.shape[1] >= 128 and data.shape[2] >= 128:
        sp_raw = np.linalg.norm(aff[:3, :3], axis=0)
        data = np.transpose(data, (2, 1, 0))
        aff = np.diag([float(sp_raw[2]), float(sp_raw[1]), float(sp_raw[0]), 1.0])
    dtype = np.uint16 if int(data.max()) > 255 else np.uint8
    data = data.astype(dtype)
    hdr = nib.Nifti1Header()
    hdr.set_data_shape(data.shape)
    hdr.set_data_dtype(dtype)
    zooms = tuple(float(x) for x in np.linalg.norm(aff[:3, :3], axis=0))
    hdr.set_zooms(zooms)
    hdr.set_xyzt_units(xyz="mm")
    hdr.set_qform(aff, code=1)
    hdr.set_sform(aff, code=1)
    hdr["descrip"] = b""
    hdr["aux_file"] = b""
    hdr["db_name"] = b""
    hdr["intent_name"] = b""
    hdr.extensions.clear()
    nib.save(nib.Nifti1Image(data, aff, header=hdr), str(dst_path))
    return dst_path


def _render_2d_fusion(vol_path: Path, mask_path: Path, out_png: Path, modality: str = "CT") -> None:
    vn = nib.as_closest_canonical(nib.load(str(vol_path)))
    mn = nib.as_closest_canonical(nib.load(str(mask_path)))
    vol = np.asarray(vn.get_fdata(), dtype=np.float32)
    msk = np.rint(np.asarray(mn.get_fdata())).astype(np.int32)
    if vol.ndim == 4:
        vol = vol[..., 0]
    if msk.ndim == 4:
        msk = msk[..., 0]
    counts = np.count_nonzero(msk > 0, axis=(0, 1))
    z = int(np.argmax(counts)) if counts.max() > 0 else vol.shape[2] // 2
    sl_v = np.rot90(vol[:, :, z])
    sl_m = np.rot90(msk[:, :, z])
    w = compute_modality_windowing(vol, modality)
    lo = float(w["wl_center"]) - float(w["wl_width"]) * 0.5
    hi = float(w["wl_center"]) + float(w["wl_width"]) * 0.5
    g = np.clip((sl_v - lo) / max(hi - lo, 1e-3), 0.0, 1.0)
    rgb = np.stack([g, g, g], axis=-1) * 255.0
    fg = sl_m > 0
    if np.any(fg):
        ov = LABEL_LUT[label_ids_to_lut_indices(sl_m[fg])].astype(np.float32)
        rgb[fg] = rgb[fg] * 0.45 + ov * 0.55
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    canvas = Image.new("RGB", (640, 480), (8, 13, 21))
    im.thumbnail((620, 460), Image.Resampling.LANCZOS)
    canvas.paste(im, ((640 - im.width) // 2, (480 - im.height) // 2))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, optimize=True)


def _write_manifest(
    demo_id: str,
    title: str,
    modality: str,
    model_id: str,
    subtitle: str,
    vol_path: Path,
    mask_path: Path,
    label_map: Dict[int, Dict[str, str]],
    preview_rel: str,
    context_nifti: Path | None = None,
) -> Path:
    rows = compute_mask_statistics(vol_path, mask_path, label_names=label_map, modality=modality)
    bio = compute_clinical_biomarkers(rows, vol_path, mask_path, modality=modality, hu_verified=(modality == "CT"))
    payload: Dict[str, Any] = {
        "demo_id": demo_id,
        "title": title,
        "modality": modality,
        "model_id": model_id,
        "subtitle": subtitle,
        "working_input": str(vol_path),
        "deidentified_mask_path": str(mask_path),
        "overlay_mask_path": str(mask_path),
        "preview_url": preview_rel,
        "label_map": {str(k): v for k, v in label_map.items()},
        "statistics": rows,
        "biomarkers": bio,
        "phi_clean": True,
        "structures_count": len(rows),
    }
    if context_nifti and context_nifti.exists():
        payload["context_nifti"] = str(context_nifti)
    out_p = SAMPLES / f"demo_{demo_id}_manifest.json"
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"MANIFEST_WRITTEN: {out_p.name} structures={len(rows)}", flush=True)
    return out_p


def _run_totalseg_task(input_nii: Path, out_dir: Path, task: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mask = out_dir / f"{task}_raw_mask.nii.gz"
    if out_mask.exists() and out_mask.stat().st_size > 1000:
        print(f"REUSE_TS_MASK: {out_mask}", flush=True)
        return out_mask
    ts_py = Path(r"D:\Anaconda\envs\TotalSegmentator\python.exe")
    env = os.environ.copy()
    env["TOTALSEG_WEIGHTS_PATH"] = str(ROOT / "weights" / "totalsegmentator")
    env["nnUNet_results"] = str(ROOT / "weights" / "totalsegmentator")
    cmd = [
        str(ts_py),
        "-c",
        (
            "from totalsegmentator.python_api import totalsegmentator; "
            f"totalsegmentator(r'{input_nii}', r'{out_mask}', task='{task}', ml=True, device='gpu', quiet=False)"
        ),
    ]
    print(f"RUN_TS task={task} on {input_nii.name}...", flush=True)
    subprocess.run(cmd, env=env, check=True)
    assert out_mask.exists(), f"Missing output {out_mask}"
    return out_mask


def main() -> int:
    reg = json.loads((ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in reg["models"]}
    lreg = LabelRegistry(ROOT)

    def _lmap(mid: str) -> Dict[int, Dict[str, str]]:
        raw = lreg.get_model_labels(by_id[mid])["labels"]
        return {int(x["id"]): {"key": x["key"], "en": x.get("en", x["key"]), "zh": x.get("zh", x["key"])} for x in raw if int(x["id"]) > 0}

    # 1-3 already staged cleanly if manifests exist; skip redundant re-runs
    ct_hd_vol = PUB / "ct_ribfrac10" / "ct_ribfrac10_volume.nii.gz"
    if not (SAMPLES / "demo_ct_abdomen_pelvis_manifest.json").exists():
        print("\n=== [1/6] Staging CT AMOS22 (106 structures) ===", flush=True)
        d1 = PUB / "ct_amos_abdomen"
        v1 = _save_clean_volume(RAW / "Dataset360_Amos22" / "imagesTr" / "amos126-image_0000.nii.gz", d1 / "ct_amos126_volume.nii.gz")
        m1 = _save_clean_mask_canonical(ROOT / "outputs" / "case_eb963e205e" / "segmentation_deidentified_transparent.nii.gz", d1 / "ct_amos126_mask.nii.gz")
        shutil.copy2(ROOT / "outputs" / "case_eb963e205e" / "renders_3d" / "render_3d_black.png", PUB / "public_ct_amos_3d.png")
        shutil.copy2(PUB / "public_ct_amos_3d.png", FE_PUB / "public_ct_amos_3d.png")
        _write_manifest(
            "ct_abdomen_pelvis", "CT 胸腹盆腔全景 (106结构 · AMOS22)", "CT", "ts_total",
            "真实公开 AMOS22 胸腹盆腔 CT（TotalSegmentator 106 结构实测，含髂动静脉与骨盆）。",
            v1, m1, _lmap("ts_total"), "/assets/public_samples/public_ct_amos_3d.png",
        )
    else:
        print("SKIP [1/6] demo_ct_abdomen_pelvis_manifest.json exists", flush=True)

    if not (SAMPLES / "demo_ct_kits23_renal_manifest.json").exists():
        print("\n=== [2/6] Staging CT KiTS23 (Kidney + Tumor + Cyst) ===", flush=True)
        d2 = PUB / "ct_kits23_renal"
        v2 = _save_clean_volume(RAW / "Dataset489_KiTS23" / "imagesTr" / "kits_00021_0000.nii.gz", d2 / "ct_kits23_volume.nii.gz", transpose_zyx=True)
        m2 = _save_clean_mask_canonical(RAW / "Dataset489_KiTS23" / "labelsTr" / "kits_00021.nii.gz", d2 / "ct_kits23_mask.nii.gz", transpose_zyx=True)
        kits_lm = {
            1: {"key": "kidney", "en": "kidney parenchyma", "zh": "肾实质"},
            2: {"key": "kidney_tumor", "en": "kidney tumor", "zh": "肾肿瘤"},
            3: {"key": "kidney_cyst", "en": "kidney cyst", "zh": "肾囊肿"},
        }
        _render_2d_fusion(v2, m2, PUB / "public_ct_kits23_fusion.png", modality="CT")
        shutil.copy2(PUB / "public_ct_kits23_fusion.png", FE_PUB / "public_ct_kits23_fusion.png")
        _write_manifest(
            "ct_kits23_renal", "CT 肾实质 + 肾肿瘤 + 肾囊肿 (KiTS23)", "CT", "kits23_kidney_tumor",
            "真实公开 KiTS23 增强肾脏 CT（含双肾实质、肾肿瘤与肾囊肿 3 类病灶立体建模）。",
            v2, m2, kits_lm, "/assets/public_samples/public_ct_kits23_fusion.png",
        )
    else:
        print("SKIP [2/6] demo_ct_kits23_renal_manifest.json exists", flush=True)

    if not (SAMPLES / "demo_ct_liver_segments_manifest.json").exists():
        print("\n=== [3/6] Running REAL ts_liver_segments on RibFrac10 CT ===", flush=True)
        d3 = PUB / "ct_liver_segments"
        raw_ls = _run_totalseg_task(ct_hd_vol, d3, "liver_segments")
        m3 = _save_clean_mask_canonical(raw_ls, d3 / "ct_liver_segments_mask.nii.gz")
        if raw_ls.exists():
            raw_ls.unlink(missing_ok=True)
        _render_2d_fusion(ct_hd_vol, m3, PUB / "public_ct_liver_segments_fusion.png", modality="CT")
        shutil.copy2(PUB / "public_ct_liver_segments_fusion.png", FE_PUB / "public_ct_liver_segments_fusion.png")
        _write_manifest(
            "ct_liver_segments", "CT 肝脏 Couinaud 八段 (S1–S8 实测)", "CT", "ts_liver_segments",
            "TotalSegmentator liver_segments 真实推理：将肝脏精细划分为 Couinaud S1–S8 八个外科肝段。",
            ct_hd_vol, m3, _lmap("ts_liver_segments"), "/assets/public_samples/public_ct_liver_segments_fusion.png",
        )
    else:
        print("SKIP [3/6] demo_ct_liver_segments_manifest.json exists", flush=True)

    # 4. CT-5: TotalSegmentator Liver Vessels + Hepatic Tumor (Dataset008_HepaticVessel, REAL RTX 5060 inference!)
    print("\n=== [4/6] Running REAL ts_liver_vessels on RibFrac10 CT ===", flush=True)
    d4 = PUB / "ct_liver_vessels"
    raw_lv = _run_totalseg_task(ct_hd_vol, d4, "liver_vessels")
    m4 = _save_clean_mask_canonical(raw_lv, d4 / "ct_liver_vessels_mask.nii.gz")
    if raw_lv.exists():
        raw_lv.unlink(missing_ok=True)
    lv_lm = _lmap("ts_liver_vessels") if "ts_liver_vessels" in by_id else {
        1: {"key": "liver_vessels", "en": "hepatic vessels", "zh": "肝内门静脉与肝静脉"},
        2: {"key": "liver_tumor", "en": "liver tumor", "zh": "肝脏肿瘤"},
    }
    _render_2d_fusion(ct_hd_vol, m4, PUB / "public_ct_liver_vessels_fusion.png", modality="CT")
    shutil.copy2(PUB / "public_ct_liver_vessels_fusion.png", FE_PUB / "public_ct_liver_vessels_fusion.png")
    _write_manifest(
        "ct_liver_vessels", "CT 肝内血管树 + 病灶 (TotalSegmentator 实测)", "CT", "ts_liver_vessels",
        "TotalSegmentator liver_vessels 真实推理：提取肝内门静脉与肝静脉分支结构。",
        ct_hd_vol, m4, lv_lm, "/assets/public_samples/public_ct_liver_vessels_fusion.png",
    )

    # 5. MRI-2: AMOS22 Real Abdominal MRI + REAL ts_total_mr (50-organ MRI model!)
    print("\n=== [5/6] Running REAL ts_total_mr on AMOS22 Abdominal MRI (amos600) ===", flush=True)
    d5 = PUB / "mri_amos_abdomen"
    v5 = _save_clean_volume(RAW / "Dataset360_Amos22" / "imagesTr" / "amos600-image_0000.nii.gz", d5 / "mri_amos600_volume.nii.gz")
    raw_mr = _run_totalseg_task(v5, d5, "total_mr")
    m5 = _save_clean_mask_canonical(raw_mr, d5 / "mri_amos600_total_mr_mask.nii.gz")
    if raw_mr.exists():
        raw_mr.unlink(missing_ok=True)
    _render_2d_fusion(v5, m5, PUB / "public_mri_abdomen_fusion.png", modality="MR")
    shutil.copy2(PUB / "public_mri_abdomen_fusion.png", FE_PUB / "public_mri_abdomen_fusion.png")
    _write_manifest(
        "mri_amos_abdomen", "MRI 腹部多器官 3D (TotalSegmentator MRI 实测)", "MR", "ts_total_mr",
        "真实公开 AMOS22 腹部 3D MRI（TotalSegmentator total_mr 50器官高清模型实测）。",
        v5, m5, _lmap("ts_total_mr"), "/assets/public_samples/public_mri_abdomen_fusion.png",
    )

    # 6. MRI-3: ACDC Real Cardiac Short-Axis Cine MRI (RV / MYO / LV)
    print("\n=== [6/6] Staging MRI ACDC Cardiac Short-Axis (RV/MYO/LV) ===", flush=True)
    d6 = PUB / "mri_acdc_cardiac"
    v6 = _save_clean_volume(RAW / "Dataset100_ACDC" / "imagesTr" / "patient011_frame01_0000.nii.gz", d6 / "mri_acdc_volume.nii.gz", transpose_zyx=True)
    m6 = _save_clean_mask_canonical(RAW / "Dataset100_ACDC" / "labelsTr" / "patient011_frame01.nii.gz", d6 / "mri_acdc_mask.nii.gz", transpose_zyx=True)
    acdc_lm = {
        1: {"key": "right_ventricle", "en": "right ventricle (RV)", "zh": "右心室腔 (RV)"},
        2: {"key": "myocardium", "en": "left ventricular myocardium (MYO)", "zh": "左室心肌 (MYO)"},
        3: {"key": "left_ventricle", "en": "left ventricle cavity (LV)", "zh": "左心室腔 (LV)"},
    }
    _render_2d_fusion(v6, m6, PUB / "public_mri_acdc_cardiac_fusion.png", modality="MR")
    shutil.copy2(PUB / "public_mri_acdc_cardiac_fusion.png", FE_PUB / "public_mri_acdc_cardiac_fusion.png")
    _write_manifest(
        "mri_acdc_cardiac", "MRI 心脏短轴心腔 (ACDC 右室/心肌/左室)", "MR", "ts_total_mr",
        "真实公开 ACDC 心脏短轴电影 MRI（右心室 RV、左室心肌 MYO、左心室腔 LV 三维重建）。",
        v6, m6, acdc_lm, "/assets/public_samples/public_mri_acdc_cardiac_fusion.png",
    )

    print("\nCT + MRI REAL PUBLIC EXAMPLES COMPLETE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
