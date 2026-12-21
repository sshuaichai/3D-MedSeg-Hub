"""
3D Quantitative Morphometry, Clinical Derived Biomarkers, and Multi-Format Export.

Supports:
- Bilingual EN+ZH anatomical structure names
- Volume (mL), surface area (cm²), equivalent diameter (mm), sphericity,
  bounding box (mm), approximate max diameter (mm), centroid (voxel & mm),
  connected components count, and full intensity/HU distribution
- Clinical derived biomarkers: bilateral symmetry/asymmetry, pulmonary LAA-950%,
  liver-spleen HU difference & ratio, vertebral trabecular HU, body composition
- 4-sheet formatted Excel (.xlsx), CSV, and JSON exports
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.measure import marching_cubes, mesh_surface_area


def convert_dicom_dir_to_nifti(dicom_dir: Path, out_nifti_path: Path) -> Path:
    """Backward-compatible wrapper returning only the converted NIfTI path."""
    from image_io import convert_dicom_dir_to_nifti as _conv

    nifti_path, _ = _conv(dicom_dir, out_nifti_path)
    return nifti_path


def _resolve_label_info(
    lbl: int,
    label_map: Optional[Dict[Any, Any]] = None,
) -> Tuple[str, str, str]:
    """Return (structure_key, structure_name_en, structure_name_zh)."""
    if not label_map:
        return f"Structure_{lbl}", f"Structure_{lbl}", f"结构_{lbl}"
    entry = label_map.get(lbl)
    if entry is None:
        entry = label_map.get(str(lbl))
    if isinstance(entry, dict):
        key = str(entry.get("key") or entry.get("en") or f"Structure_{lbl}")
        en = str(entry.get("en") or key)
        zh = str(entry.get("zh") or en)
        return key, en, zh
    if isinstance(entry, str):
        return entry, entry, entry
    return f"Structure_{lbl}", f"Structure_{lbl}", f"结构_{lbl}"


def _compute_roi_surface_metrics(
    region_mask: np.ndarray,
    zooms: Tuple[float, float, float],
    affine: np.ndarray,
    slices: Tuple[slice, slice, slice],
) -> Tuple[Optional[float], Optional[float]]:
    """Compute surface area (cm²) and approximate max 3D diameter (mm) on cropped ROI."""
    try:
        # Pad 1 voxel of zeros so marching_cubes closes surfaces touching bbox edges
        padded = np.pad(region_mask.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)
        verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=zooms)
        area_mm2 = float(mesh_surface_area(verts, faces))
        area_cm2 = area_mm2 / 100.0

        # Approximate max diameter cleanly via axis/extreme-vertex sampling (O(N) fast!)
        if len(verts) > 600:
            step = max(1, len(verts) // 600)
            pts = verts[::step]
        else:
            pts = verts
        # Add 6 cardinal extreme vertices
        extremes = []
        for ax in range(3):
            extremes.append(verts[np.argmin(verts[:, ax])])
            extremes.append(verts[np.argmax(verts[:, ax])])
        pts = np.vstack([pts, np.array(extremes)])
        # Pairwise max distance on sampled boundary points
        diff = pts[:, None, :] - pts[None, :, :]
        max_d = float(np.sqrt(np.max(np.sum(diff * diff, axis=-1))))
        return round(area_cm2, 2), round(max_d, 2)
    except Exception:
        return None, None


def _collect_region_stats(
    lbl: int,
    region: np.ndarray,
    img_data: np.ndarray,
    same_shape: bool,
    zooms: Tuple[float, float, float],
    affine: np.ndarray,
    voxel_vol_mm3: float,
    label_names: Optional[Dict[Any, Any]],
    compute_surface: bool,
    offset: Tuple[int, int, int] = (0, 0, 0),
    roi_bbox: Optional[Tuple[slice, slice, slice]] = None,
) -> Optional[Dict[str, Any]]:
    voxel_count = int(np.count_nonzero(region))
    if voxel_count == 0:
        return None

    key, name_en, name_zh = _resolve_label_info(lbl, label_names)
    vol_mm3 = voxel_count * voxel_vol_mm3
    volume_ml = vol_mm3 / 1000.0
    equiv_diam_mm = (6.0 * vol_mm3 / math.pi) ** (1.0 / 3.0)

    if roi_bbox is not None:
        sl = roi_bbox
        roi = region
        ox, oy, oz = int(sl[0].start), int(sl[1].start), int(sl[2].start)
        bbox_mm = [round((int(sl[i].stop - sl[i].start)) * zooms[i], 1) for i in range(3)]
        # Fast centroid using 1D projections inside ROI
        c0 = float(np.sum(roi.sum(axis=(1, 2)) * np.arange(roi.shape[0])) / voxel_count) + ox
        c1 = float(np.sum(roi.sum(axis=(0, 2)) * np.arange(roi.shape[1])) / voxel_count) + oy
        c2 = float(np.sum(roi.sum(axis=(0, 1)) * np.arange(roi.shape[2])) / voxel_count) + oz
        centroid_vox = np.array([c0, c1, c2], dtype=np.float64)
        img_vals_src = img_data[sl] if same_shape else None
    else:
        coords = np.argwhere(region)
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        sl = (
            slice(int(mins[0]), int(maxs[0]) + 1),
            slice(int(mins[1]), int(maxs[1]) + 1),
            slice(int(mins[2]), int(maxs[2]) + 1),
        )
        bbox_mm = [round((int(maxs[i] - mins[i]) + 1) * zooms[i], 1) for i in range(3)]
        centroid_vox = coords.mean(axis=0) + np.array(offset, dtype=np.float64)
        roi = region[sl]
        img_vals_src = img_data

    centroid_mm_arr = affine[:3, :3] @ centroid_vox + affine[:3, 3]
    _, n_comp = ndimage.label(roi)

    surface_area_cm2: Optional[float] = None
    max_diameter_mm: Optional[float] = None
    sphericity: Optional[float] = None
    if compute_surface and voxel_count >= 4:
        surface_area_cm2, max_diameter_mm = _compute_roi_surface_metrics(roi, zooms, affine, sl)
        if surface_area_cm2 and surface_area_cm2 > 0:
            area_mm2 = surface_area_cm2 * 100.0
            sph = (math.pi ** (1.0 / 3.0)) * ((6.0 * vol_mm3) ** (2.0 / 3.0)) / area_mm2
            sphericity = round(min(1.0, max(0.0, float(sph))), 3)

    row: Dict[str, Any] = {
        "label_id": lbl,
        "structure_key": key,
        "structure_name": f"{name_zh} ({name_en})" if name_zh != name_en else name_en,
        "structure_name_zh": name_zh,
        "structure_name_en": name_en,
        "voxel_count": voxel_count,
        "volume_ml": round(volume_ml, 3),
        "surface_area_cm2": surface_area_cm2,
        "equiv_diameter_mm": round(equiv_diam_mm, 2),
        "max_diameter_mm": max_diameter_mm,
        "sphericity": sphericity,
        "bbox_mm": f"{bbox_mm[0]}×{bbox_mm[1]}×{bbox_mm[2]}",
        "components_count": int(n_comp),
        "centroid_voxel": [round(float(centroid_vox[0]), 1), round(float(centroid_vox[1]), 1), round(float(centroid_vox[2]), 1)],
        "centroid_mm": [round(float(centroid_mm_arr[0]), 1), round(float(centroid_mm_arr[1]), 1), round(float(centroid_mm_arr[2]), 1)],
        "mean_intensity": None,
        "std_intensity": None,
        "median_intensity": None,
        "iqr_intensity": None,
        "p05_intensity": None,
        "p95_intensity": None,
        "min_intensity": None,
        "max_intensity": None,
    }
    if same_shape and img_vals_src is not None:
        vals = img_vals_src[roi] if roi_bbox is not None else img_vals_src[region]
        p05, q25, med, q75, p95 = np.percentile(vals, [5, 25, 50, 75, 95])
        row["mean_intensity"] = round(float(np.mean(vals)), 2)
        row["std_intensity"] = round(float(np.std(vals)), 2)
        row["median_intensity"] = round(float(med), 2)
        row["iqr_intensity"] = round(float(q75 - q25), 2)
        row["p05_intensity"] = round(float(p05), 2)
        row["p95_intensity"] = round(float(p95), 2)
        row["min_intensity"] = round(float(np.min(vals)), 2)
        row["max_intensity"] = round(float(np.max(vals)), 2)
    return row


def compute_mask_statistics(
    image_path: Path,
    mask_path: Path,
    label_names: Optional[Dict[Any, Any]] = None,
    sub_masks: Optional[Dict[str, str]] = None,
    modality: str = "CT",
    compute_surface: bool = True,
    task_to_global: Optional[Dict[str, Dict[str, int]]] = None,
) -> List[Dict[str, Any]]:
    """
    Compute rich 3D morphometric and intensity statistics.
    When `sub_masks` is provided (e.g., CADS multi-task outputs), statistics are
    computed directly from the un-clipped per-task masks (taking the union per
    global ID) so overlapping organs never lose voxels.
    """
    img_nii = nib.as_closest_canonical(nib.load(str(image_path)))
    mask_nii = nib.as_closest_canonical(nib.load(str(mask_path)))

    img_data = img_nii.get_fdata(dtype=np.float32)
    if img_data.ndim == 4:
        img_data = img_data[..., 0]
    mask_data = np.rint(mask_nii.get_fdata()).astype(np.int32)
    if mask_data.ndim == 4:
        mask_data = mask_data[..., 0]

    zooms_raw = mask_nii.header.get_zooms()[:3]
    zooms = (float(zooms_raw[0]), float(zooms_raw[1]), float(zooms_raw[2]))
    voxel_vol_mm3 = zooms[0] * zooms[1] * zooms[2]
    affine = mask_nii.affine
    same_shape = img_data.shape[:3] == mask_data.shape[:3]

    # Overlap-free path for multi-task CADS outputs
    if sub_masks:
        if task_to_global is None:
            cads_lm = Path(__file__).resolve().parent.parent / "subprojects" / "cads" / "label_map.json"
            if cads_lm.exists():
                task_to_global = json.loads(cads_lm.read_text(encoding="utf-8")).get("task_to_global") or {}
        if task_to_global:
            union_regions: Dict[int, np.ndarray] = {}
            for tid_str, mpath_str in sub_masks.items():
                mp = Path(mpath_str)
                mapping = task_to_global.get(str(tid_str))
                if not mp.exists() or not mapping:
                    continue
                sub_nii = nib.as_closest_canonical(nib.load(str(mp)))
                sub_arr = np.rint(sub_nii.get_fdata()).astype(np.int32)
                if sub_arr.ndim == 4:
                    sub_arr = sub_arr[..., 0]
                if sub_arr.shape[:3] != mask_data.shape[:3]:
                    continue
                for lid in [int(v) for v in np.unique(sub_arr) if int(v) > 0]:
                    gid = int(mapping.get(str(lid), 0))
                    if gid <= 0:
                        continue
                    reg = sub_arr == lid
                    if gid in union_regions:
                        union_regions[gid] |= reg
                    else:
                        union_regions[gid] = reg
            if union_regions:
                rows_sub: List[Dict[str, Any]] = []
                for gid in sorted(union_regions.keys()):
                    row = _collect_region_stats(
                        gid, union_regions[gid], img_data, same_shape, zooms, affine, voxel_vol_mm3, label_names, compute_surface
                    )
                    if row:
                        rows_sub.append(row)
                return rows_sub

    objects = ndimage.find_objects(mask_data)
    rows: List[Dict[str, Any]] = []
    for idx, sl in enumerate(objects):
        if sl is None:
            continue
        lbl = idx + 1
        roi = mask_data[sl] == lbl
        row = _collect_region_stats(
            lbl, roi, img_data, same_shape, zooms, affine, voxel_vol_mm3, label_names, compute_surface, roi_bbox=sl
        )
        if row:
            rows.append(row)
    return rows


def compute_clinical_biomarkers(
    stats_rows: List[Dict[str, Any]],
    image_path: Optional[Path] = None,
    mask_path: Optional[Path] = None,
    modality: str = "CT",
    hu_verified: Optional[bool] = None,
) -> Dict[str, Any]:
    """Derive clinically meaningful composite biomarkers and bilateral symmetry tables."""
    by_key: Dict[str, Dict[str, Any]] = {r.get("structure_key", ""): r for r in stats_rows}
    notes: List[str] = []

    # 1. Bilateral symmetry analysis (geometry-only, always valid!)
    paired_defs = [
        ("kidney", "肾脏", ["kidney_left"], ["kidney_right"]),
        ("lung_total", "全肺", ["lung_upper_lobe_left", "lung_lower_lobe_left"], ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]),
        ("adrenal_gland", "肾上腺", ["adrenal_gland_left"], ["adrenal_gland_right"]),
        ("femur", "股骨", ["femur_left"], ["femur_right"]),
        ("humerus", "肱骨", ["humerus_left"], ["humerus_right"]),
        ("hip", "髋骨", ["hip_left"], ["hip_right"]),
        ("scapula", "肩胛骨", ["scapula_left"], ["scapula_right"]),
        ("clavicula", "锁骨", ["clavicula_left"], ["clavicula_right"]),
        ("iliopsoas", "髂腰肌", ["iliopsoas_left"], ["iliopsoas_right"]),
        ("gluteus_maximus", "臀大肌", ["gluteus_maximus_left"], ["gluteus_maximus_right"]),
        ("autochthon", "竖脊肌", ["autochthon_left"], ["autochthon_right"]),
    ]

    symmetry: List[Dict[str, Any]] = []
    for pair_key, pair_zh, left_keys, right_keys in paired_defs:
        l_rows = [by_key[k] for k in left_keys if k in by_key]
        r_rows = [by_key[k] for k in right_keys if k in by_key]
        if l_rows and r_rows:
            lv = sum(float(r["volume_ml"]) for r in l_rows)
            rv = sum(float(r["volume_ml"]) for r in r_rows)
            mean_lr = (lv + rv) / 2.0
            asym_pct = (abs(lv - rv) / mean_lr * 100.0) if mean_lr > 0 else 0.0
            symmetry.append(
                {
                    "organ_key": pair_key,
                    "organ_zh": pair_zh,
                    "left_volume_ml": round(lv, 2),
                    "right_volume_ml": round(rv, 2),
                    "diff_ml": round(lv - rv, 2),
                    "asymmetry_pct": round(asym_pct, 2),
                }
            )

    pulmonary: Dict[str, Any] = {}
    hepatic: Dict[str, Any] = {}
    vertebrae_hu: List[Dict[str, Any]] = []
    body_comp: Dict[str, Any] = {}

    is_ct = str(modality).upper() == "CT"
    img_data: Optional[np.ndarray] = None
    mask_data: Optional[np.ndarray] = None
    if is_ct and image_path and mask_path and Path(image_path).exists() and Path(mask_path).exists():
        img_nii = nib.as_closest_canonical(nib.load(str(image_path)))
        msk_nii = nib.as_closest_canonical(nib.load(str(mask_path)))
        arr_i = img_nii.get_fdata(dtype=np.float32)
        arr_m = np.rint(msk_nii.get_fdata()).astype(np.int32)
        if arr_i.ndim == 4:
            arr_i = arr_i[..., 0]
        if arr_m.ndim == 4:
            arr_m = arr_m[..., 0]
        if arr_i.shape[:3] == arr_m.shape[:3]:
            img_data = arr_i
            mask_data = arr_m

    # Verify HU calibration before emitting HU-threshold clinical biomarkers
    if hu_verified is None:
        if is_ct and img_data is not None and img_data.size > 0:
            sample = img_data.reshape(-1)[::max(1, img_data.size // 200_000)]
            hu_ok = bool(np.min(sample) <= -900.0 and np.max(sample) >= 100.0 and np.percentile(sample, 2) <= -500.0)
        else:
            hu_ok = False
    else:
        hu_ok = bool(hu_verified and is_ct)

    if is_ct and not hu_ok:
        notes.append("未确认体素值为标准 CT HU 单位，已跳过 LAA-950%、肝脾密度差及骨密度 HU 阈值提示。")

    # 2. CT Pulmonary metrics (LAA-950% only when HU verified)
    lung_keys = [
        "lung_upper_lobe_left",
        "lung_lower_lobe_left",
        "lung_upper_lobe_right",
        "lung_middle_lobe_right",
        "lung_lower_lobe_right",
        "lung_left",
        "lung_right",
    ]
    present_lungs = [by_key[k] for k in lung_keys if k in by_key]
    if present_lungs:
        lobe_rows = [by_key[k] for k in lung_keys[:5] if k in by_key]
        use_rows = lobe_rows if lobe_rows else present_lungs
        total_lung_ml = sum(float(r["volume_ml"]) for r in use_rows)
        pulmonary["total_lung_volume_ml"] = round(total_lung_ml, 2)
        l_ml = sum(float(r["volume_ml"]) for r in use_rows if "left" in r["structure_key"])
        r_ml = sum(float(r["volume_ml"]) for r in use_rows if "right" in r["structure_key"])
        pulmonary["left_lung_volume_ml"] = round(l_ml, 2)
        pulmonary["right_lung_volume_ml"] = round(r_ml, 2)
        if hu_ok and img_data is not None and mask_data is not None:
            lids = [int(r["label_id"]) for r in use_rows]
            lung_mask = np.isin(mask_data, lids)
            lung_vals = img_data[lung_mask]
            if lung_vals.size > 0:
                laa950 = float(np.count_nonzero(lung_vals < -950.0) / lung_vals.size * 100.0)
                pulmonary["laa_950_pct"] = round(laa950, 2)
                pulmonary["mean_lung_density_hu"] = round(float(np.mean(lung_vals)), 1)

    # 3. CT Hepatic metrics
    if "liver" in by_key:
        liv = by_key["liver"]
        hepatic["liver_volume_ml"] = liv["volume_ml"]
        if hu_ok:
            hepatic["liver_mean_hu"] = liv["mean_intensity"]
            hepatic["liver_median_hu"] = liv["median_intensity"]
            if "spleen" in by_key:
                spl = by_key["spleen"]
                hepatic["spleen_mean_hu"] = spl["mean_intensity"]
                if liv["mean_intensity"] is not None and spl["mean_intensity"] is not None:
                    diff = float(liv["mean_intensity"]) - float(spl["mean_intensity"])
                    hepatic["liver_minus_spleen_hu"] = round(diff, 2)
                    if float(spl["mean_intensity"]) > 0:
                        hepatic["liver_spleen_ratio"] = round(float(liv["mean_intensity"]) / float(spl["mean_intensity"]), 3)
                    hepatic["steatosis_hint"] = "提示肝衰减偏低（L-S < -10 HU），可结合临床评估脂肪肝" if diff < -10 else "肝脾密度比处于常见参考区间"

    # 4. Vertebral trabecular HU (only when HU verified)
    if hu_ok:
        for r in stats_rows:
            k = r.get("structure_key", "")
            if k.startswith("vertebrae_") and r.get("mean_intensity") is not None:
                vertebrae_hu.append(
                    {
                        "structure_key": k,
                        "structure_name_zh": r["structure_name_zh"],
                        "volume_ml": r["volume_ml"],
                        "mean_hu": r["mean_intensity"],
                        "median_hu": r["median_intensity"],
                    }
                )

    # 5. Body composition metrics
    for k, label_zh in [
        ("subcutaneous_fat", "皮下脂肪"),
        ("torso_fat", "躯干/内脏脂肪"),
        ("skeletal_muscle", "骨骼肌"),
        ("muscle", "肌肉"),
    ]:
        if k in by_key:
            body_comp[k] = {
                "label_zh": label_zh,
                "volume_ml": by_key[k]["volume_ml"],
                "mean_hu": by_key[k]["mean_intensity"] if hu_ok else None,
            }

    return {
        "modality": modality,
        "hu_verified": hu_ok,
        "notes": notes,
        "total_structures": len(stats_rows),
        "total_segmented_volume_ml": round(sum(float(r["volume_ml"]) for r in stats_rows), 2),
        "symmetry": symmetry,
        "pulmonary": pulmonary,
        "hepatic": hepatic,
        "vertebrae_hu": vertebrae_hu,
        "body_composition": body_comp,
    }


def export_statistics_to_excel(
    stats_rows: List[Dict[str, Any]],
    output_xlsx: Path,
    meta: Optional[Dict[str, Any]] = None,
    biomarkers: Optional[Dict[str, Any]] = None,
) -> Path:
    """Export a clean 4-sheet clinical quantitative Excel workbook."""
    output_xlsx = Path(output_xlsx).resolve()
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)

    # Sheet 1: Clinical Overview & Derived Biomarkers
    overview_rows: List[Dict[str, Any]] = []
    if biomarkers:
        overview_rows.append({"类别": "总体", "指标": "检出解剖结构数", "数值": biomarkers.get("total_structures")})
        overview_rows.append({"类别": "总体", "指标": "分割总体积 (mL)", "数值": biomarkers.get("total_segmented_volume_ml")})
        for k, v in (biomarkers.get("pulmonary") or {}).items():
            overview_rows.append({"类别": "肺部定量", "指标": k, "数值": v})
        for k, v in (biomarkers.get("hepatic") or {}).items():
            overview_rows.append({"类别": "肝脏定量", "指标": k, "数值": v})
        for k, v in (biomarkers.get("body_composition") or {}).items():
            overview_rows.append({"类别": "体成分", "指标": f"{v['label_zh']} 体积 (mL)", "数值": v["volume_ml"]})
            overview_rows.append({"类别": "体成分", "指标": f"{v['label_zh']} 均值 (HU)", "数值": v["mean_hu"]})
        for vrow in (biomarkers.get("vertebrae_hu") or []):
            overview_rows.append({"类别": "椎体骨密度", "指标": f"{vrow['structure_name_zh']} 均值/中位 HU", "数值": f"{vrow['mean_hu']} / {vrow['median_hu']}"})
    else:
        overview_rows.append({"类别": "总体", "指标": "检出解剖结构数", "数值": len(stats_rows)})

    # Sheet 2: Full 3D Organ Morphometry
    df_organs = pd.DataFrame(stats_rows)
    rename_map = {
        "label_id": "标签编号",
        "structure_key": "标准键名",
        "structure_name_zh": "中文名称",
        "structure_name_en": "英文名称",
        "voxel_count": "体素数",
        "volume_ml": "体积 (mL)",
        "surface_area_cm2": "表面积 (cm²)",
        "equiv_diameter_mm": "等效球径 (mm)",
        "max_diameter_mm": "近似最大径 (mm)",
        "sphericity": "球形度",
        "bbox_mm": "外接框 (mm)",
        "components_count": "连通域数",
        "mean_intensity": "平均灰度/HU",
        "std_intensity": "标准差 (SD)",
        "median_intensity": "中位数",
        "iqr_intensity": "四分位距 (IQR)",
        "p05_intensity": "P5",
        "p95_intensity": "P95",
        "min_intensity": "最小值",
        "max_intensity": "最大值",
    }
    keep_cols = [c for c in rename_map.keys() if c in df_organs.columns]
    df_organs = df_organs[keep_cols].rename(columns=rename_map) if keep_cols else df_organs

    # Sheet 3: Bilateral Symmetry
    sym_rows = (biomarkers or {}).get("symmetry") or []
    df_sym = pd.DataFrame(sym_rows).rename(
        columns={
            "organ_key": "结构键",
            "organ_zh": "成对脏器",
            "left_volume_ml": "左侧体积 (mL)",
            "right_volume_ml": "右侧体积 (mL)",
            "diff_ml": "左-右差值 (mL)",
            "asymmetry_pct": "不对称率 (%)",
        }
    ) if sym_rows else pd.DataFrame([{"提示": "当前分割任务未包含成对双侧结构"}])

    # Sheet 4: Provenance
    meta_rows = [
        {"项目": k, "数值": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)}
        for k, v in (meta or {}).items()
    ]
    df_meta = pd.DataFrame(meta_rows) if meta_rows else pd.DataFrame([{"项目": "说明", "数值": "3D MedSeg Hub"}])

    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        pd.DataFrame(overview_rows).to_excel(writer, sheet_name="临床概览与衍生指标", index=False)
        df_organs.to_excel(writer, sheet_name="3D器官定量统计", index=False)
        df_sym.to_excel(writer, sheet_name="双侧对称性分析", index=False)
        df_meta.to_excel(writer, sheet_name="运行参数与模型溯源", index=False)

    return output_xlsx


def export_statistics_to_csv(stats_rows: List[Dict[str, Any]], output_csv: Path) -> Path:
    output_csv = Path(output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(stats_rows)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return output_csv


def export_statistics_to_json(
    stats_rows: List[Dict[str, Any]],
    output_json: Path,
    biomarkers: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Path:
    output_json = Path(output_json).resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta or {},
        "biomarkers": biomarkers or {},
        "structures": stats_rows,
    }
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_json
