"""
Smart Medical Image I/O for 3D MedSeg Hub.

Auto-detects input format (NIfTI, NRRD, MHA/MHD, DICOM directory with multiple
series), converts non-NIfTI formats losslessly via SimpleITK, and infers CT vs MR
modality with recommended initial window/level and clinical preset hints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np


IMAGE_2D_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
SUPPORTED_IMAGE_EXTS = (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd", ".dcm") + IMAGE_2D_EXTS


def is_nifti_path(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".nii.gz") or name.endswith(".nii")


def inspect_input_path(path: Path) -> Dict[str, Any]:
    """Identify whether a path is a NIfTI, NRRD/MHA/MHD, single DICOM, or DICOM folder."""
    p = Path(path).resolve()
    if not p.exists():
        return {"exists": False, "kind": "missing", "path": str(p)}
    if p.is_dir():
        series = scan_dicom_directory(p)
        return {
            "exists": True,
            "kind": "dicom_dir" if series else "empty_dir",
            "path": str(p),
            "series_count": len(series),
            "series": series,
        }
    name_l = p.name.lower()
    if name_l.endswith(".nii.gz") or name_l.endswith(".nii"):
        return {"exists": True, "kind": "nifti", "path": str(p)}
    if name_l.endswith((".nrrd", ".mha", ".mhd")):
        return {"exists": True, "kind": "sitk_volume", "path": str(p)}
    if name_l.endswith(".dcm"):
        return {"exists": True, "kind": "dicom_file", "path": str(p)}
    if name_l.endswith(IMAGE_2D_EXTS):
        return {"exists": True, "kind": "image_2d", "path": str(p)}
    return {"exists": True, "kind": "unknown", "path": str(p)}


def _read_dicom_tags(dcm_path: str) -> Dict[str, Any]:
    try:
        import pydicom

        ds = pydicom.dcmread(dcm_path, stop_before_pixels=True, force=True)
        return {
            "patient_id": str(getattr(ds, "PatientID", "") or ""),
            "patient_name": str(getattr(ds, "PatientName", "") or ""),
            "study_date": str(getattr(ds, "StudyDate", "") or ""),
            "modality": str(getattr(ds, "Modality", "") or ""),
            "series_description": str(getattr(ds, "SeriesDescription", "") or ""),
            "slice_thickness": float(getattr(ds, "SliceThickness", 0.0) or 0.0) if getattr(ds, "SliceThickness", None) not in (None, "") else None,
            "manufacturer": str(getattr(ds, "Manufacturer", "") or ""),
        }
    except Exception:
        return {}


def scan_dicom_directory(dicom_dir: Path, max_depth: int = 2) -> List[Dict[str, Any]]:
    """Scan a directory (up to max_depth) for DICOM series using SimpleITK GDCM."""
    import SimpleITK as sitk

    dicom_dir = Path(dicom_dir).resolve()
    candidate_dirs: List[Path] = [dicom_dir]
    if max_depth >= 1:
        for d1 in sorted(dicom_dir.iterdir()):
            if d1.is_dir():
                candidate_dirs.append(d1)
                if max_depth >= 2:
                    for d2 in sorted(d1.iterdir()):
                        if d2.is_dir():
                            candidate_dirs.append(d2)

    reader = sitk.ImageSeriesReader()
    seen_uids = set()
    series_list: List[Dict[str, Any]] = []

    for folder in candidate_dirs:
        try:
            sids = reader.GetGDCMSeriesIDs(str(folder))
        except Exception:
            continue
        if not sids:
            continue
        for sid in sids:
            if sid in seen_uids:
                continue
            files = list(reader.GetGDCMSeriesFileNames(str(folder), sid))
            if not files:
                continue
            seen_uids.add(sid)
            tags = _read_dicom_tags(files[0])
            series_list.append(
                {
                    "series_uid": sid,
                    "folder": str(folder),
                    "num_slices": len(files),
                    "modality": tags.get("modality") or "UNKNOWN",
                    "series_description": tags.get("series_description") or folder.name,
                    "patient_id": tags.get("patient_id") or "",
                    "study_date": tags.get("study_date") or "",
                    "slice_thickness": tags.get("slice_thickness"),
                    "manufacturer": tags.get("manufacturer") or "",
                    "first_file": files[0],
                }
            )

    series_list.sort(key=lambda x: x["num_slices"], reverse=True)
    return series_list


def convert_dicom_dir_to_nifti(
    dicom_dir: Path,
    out_nifti_path: Path,
    series_uid: Optional[str] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Convert a selected (or largest) DICOM series folder to lossless NIfTI."""
    import SimpleITK as sitk

    dicom_dir = Path(dicom_dir).resolve()
    out_nifti_path = Path(out_nifti_path).resolve()
    out_nifti_path.parent.mkdir(parents=True, exist_ok=True)

    series_list = scan_dicom_directory(dicom_dir)
    if not series_list:
        raise ValueError(f"目录 {dicom_dir} 中未检测到有效的 DICOM 序列。")

    chosen = series_list[0]
    if series_uid:
        hit = next((s for s in series_list if s["series_uid"] == series_uid), None)
        if hit is not None:
            chosen = hit

    reader = sitk.ImageSeriesReader()
    files = list(reader.GetGDCMSeriesFileNames(chosen["folder"], chosen["series_uid"]))
    reader.SetFileNames(files)
    image = reader.Execute()
    sitk.WriteImage(image, str(out_nifti_path))

    meta = dict(chosen)
    meta["spacing"] = [round(float(x), 3) for x in image.GetSpacing()]
    meta["size"] = [int(x) for x in image.GetSize()]
    return out_nifti_path, meta


def load_or_convert_to_nifti(
    input_path: Path,
    out_nifti_path: Path,
    series_uid: Optional[str] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Ensure any supported medical image input is available as a NIfTI file with metadata."""
    info = inspect_input_path(input_path)
    kind = info["kind"]
    p = Path(input_path).resolve()

    if kind == "nifti":
        nii = nib.load(str(p))
        data = nii.get_fdata(dtype=np.float32)
        if data.ndim == 4:
            data = data[..., 0]
        zooms = [round(float(z), 3) for z in nii.header.get_zooms()[:3]]
        mod_info = detect_modality_and_window(data)
        return p, {
            "source_kind": "nifti",
            "input_name": p.name,
            "size": [int(x) for x in data.shape[:3]],
            "spacing": zooms,
            **mod_info,
        }

    if kind == "dicom_dir":
        nifti_path, dcm_meta = convert_dicom_dir_to_nifti(p, out_nifti_path, series_uid=series_uid)
        nii = nib.load(str(nifti_path))
        data = nii.get_fdata(dtype=np.float32)
        mod_info = detect_modality_and_window(data, dicom_meta=dcm_meta)
        return nifti_path, {"source_kind": "dicom_dir", "input_name": p.name, **dcm_meta, **mod_info}

    if kind in ("sitk_volume", "dicom_file"):
        import SimpleITK as sitk

        out_nifti_path = Path(out_nifti_path).resolve()
        out_nifti_path.parent.mkdir(parents=True, exist_ok=True)
        img = sitk.ReadImage(str(p))
        sitk.WriteImage(img, str(out_nifti_path))
        nii = nib.load(str(out_nifti_path))
        data = nii.get_fdata(dtype=np.float32)
        dcm_meta = _read_dicom_tags(str(p)) if kind == "dicom_file" else None
        mod_info = detect_modality_and_window(data, dicom_meta=dcm_meta)
        return out_nifti_path, {
            "source_kind": kind,
            "input_name": p.name,
            "size": [int(x) for x in data.shape[:3]],
            "spacing": [round(float(x), 3) for x in img.GetSpacing()[:3]],
            **(dcm_meta or {}),
            **mod_info,
        }

    if kind == "image_2d":
        from PIL import Image

        out_nifti_path = Path(out_nifti_path).resolve()
        out_nifti_path.parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(str(p))
        raw_arr = np.asarray(im)
        if raw_arr.ndim == 3 and raw_arr.shape[2] >= 3:
            rgb_f = raw_arr[..., :3].astype(np.float32)
            gray = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
        else:
            gray = raw_arr.astype(np.float32)
        vol_3d = gray[:, :, None]
        nib.save(nib.Nifti1Image(vol_3d, np.eye(4)), str(out_nifti_path))
        p02, p98 = float(np.percentile(gray, 2)), float(np.percentile(gray, 98))
        vmin, vmax = float(np.min(gray)), float(np.max(gray))
        return out_nifti_path, {
            "source_kind": "image_2d",
            "input_name": p.name,
            "size": [int(vol_3d.shape[0]), int(vol_3d.shape[1]), 1],
            "spacing": [1.0, 1.0, 1.0],
            "modality": "US",
            "hu_verified": False,
            "wl_center": round((p02 + p98) / 2.0, 1),
            "wl_width": round(max(1.0, p98 - p02), 1),
            "intensity_min": round(vmin, 1),
            "intensity_max": round(vmax, 1),
            "recommended_preset_id": "ultrasound_bmode",
        }

    raise ValueError(f"不支持的影像格式或路径不存在: {input_path}")


def detect_modality_and_window(
    volume: np.ndarray,
    dicom_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Auto-detect CT vs MR and recommend initial window/level and clinical preset."""
    if volume.size == 0:
        return {
            "modality": "CT",
            "wl_center": 40.0,
            "wl_width": 400.0,
            "recommended_preset_id": "radiology_whole_body_ct",
        }

    # Subsample for speed on huge volumes
    flat = volume.reshape(-1)
    if flat.size > 200_000:
        step = max(1, flat.size // 200_000)
        sample = flat[::step]
    else:
        sample = flat

    p02, p98 = float(np.percentile(sample, 2)), float(np.percentile(sample, 98))
    vmin, vmax = float(np.min(sample)), float(np.max(sample))

    dcm_mod = str((dicom_meta or {}).get("modality", "")).upper()
    if dcm_mod in ("CT",):
        is_ct = True
    elif dcm_mod in ("MR", "MRI"):
        is_ct = False
    else:
        # Heuristic: CT has Hounsfield units with air near -1000 HU
        is_ct = (p02 < -300.0) or (vmin <= -500.0 and vmax >= 200.0)

    if is_ct:
        hu_verified = (dcm_mod == "CT") or (vmin <= -900.0 and vmax >= 100.0 and p02 <= -500.0)
        return {
            "modality": "CT",
            "hu_verified": bool(hu_verified),
            "wl_center": 40.0,
            "wl_width": 400.0,
            "intensity_min": round(vmin, 1),
            "intensity_max": round(vmax, 1),
            "recommended_preset_id": "radiology_whole_body_ct",
        }

    wl_center = (p02 + p98) / 2.0
    wl_width = max(1.0, p98 - p02)
    return {
        "modality": "MR",
        "hu_verified": False,
        "wl_center": round(wl_center, 1),
        "wl_width": round(wl_width, 1),
        "intensity_min": round(vmin, 1),
        "intensity_max": round(vmax, 1),
        "recommended_preset_id": "radiology_whole_body_mr",
    }
