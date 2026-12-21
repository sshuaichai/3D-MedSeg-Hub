"""Modality-aware auto Window/Level computation & toolbar presets (CT / MRI / US).

Handles:
- True Hounsfield Unit (HU) CT (lung/mediastinum/abdomen/bone/brain presets)
- Pre-normalized non-HU CT (e.g. [0, 1] Synapse/public benchmark volumes -> high-contrast auto presets)
- Both raw non-negative MRI and Z-score normalized MRI (retains negative voxels when present)
- Ultrasound grayscale preserving true dynamic range
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _normalize_modality(modality: str) -> str:
    m = (modality or "CT").strip().upper()
    if m.startswith("MR"):
        return "MR"
    if m.startswith("US") or "ULTRA" in m or "ECHO" in m:
        return "US"
    return "CT"


def _sample_finite(arr: np.ndarray, max_samples: int = 400_000) -> np.ndarray:
    flat = np.ravel(arr)
    if flat.size > max_samples:
        flat = flat[:: max(1, flat.size // max_samples)]
    return flat[np.isfinite(flat)]


def detect_hu_ct(arr: np.ndarray) -> bool:
    """Heuristically verify whether a volume's intensities are genuine Hounsfield Units."""
    finite = _sample_finite(arr, max_samples=200_000)
    if finite.size < 32:
        return False
    mn = float(np.min(finite))
    mx = float(np.max(finite))
    return mn <= -200.0 and mx >= 150.0 and (mx - mn) >= 400.0


def _pct_wl_ww(nz: np.ndarray, p_lo: float, p_hi: float) -> Tuple[float, float]:
    if nz.size == 0:
        return 0.5, 1.0
    lo = float(np.percentile(nz, p_lo))
    hi = float(np.percentile(nz, p_hi))
    span = hi - lo
    if not np.isfinite(span) or span < 1e-6:
        mn, mx = float(np.min(nz)), float(np.max(nz))
        span = max(mx - mn, 1e-6)
        lo, hi = mn, mn + span
    wl = round((lo + hi) / 2.0, 6)
    ww = round(max(span, 1e-6), 6)
    return wl, ww


def compute_modality_windowing(
    arr: np.ndarray,
    modality: str = "CT",
    hu_verified: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Compute sensible default (WL, WW) and modality-specific toolbar preset chips
    once per loaded volume. Gates CT HU presets strictly on HU provenance/range.
    """
    mod = _normalize_modality(modality)
    finite = _sample_finite(arr)
    if finite.size < 16:
        finite = np.array([0.0, 1.0], dtype=np.float32)
    mn, mx = float(np.min(finite)), float(np.max(finite))
    full_span = max(mx - mn, 1e-6)
    wl_full = round((mn + mx) / 2.0, 6)
    ww_full = round(full_span, 6)

    if mod == "CT":
        is_hu = bool(hu_verified) if hu_verified is not None else detect_hu_ct(finite)
        if is_hu:
            return {
                "modality": "CT",
                "intensity_units": "HU",
                "hu_verified": True,
                "wl_center": 40.0,
                "wl_width": 400.0,
                "default_preset_id": "ct_mediastinum",
                "presets": [
                    {"id": "ct_lung", "label": "肺窗", "wl": -600.0, "ww": 1500.0},
                    {"id": "ct_mediastinum", "label": "纵隔", "wl": 40.0, "ww": 400.0},
                    {"id": "ct_abdomen", "label": "腹窗", "wl": 60.0, "ww": 150.0},
                    {"id": "ct_bone", "label": "骨窗", "wl": 400.0, "ww": 1800.0},
                    {"id": "ct_brain", "label": "脑窗", "wl": 40.0, "ww": 80.0},
                ],
            }
        # Pre-normalized CT (e.g. [0, 1] Synapse / public benchmark datasets): NEVER apply HU WL=40/WW=400!
        nz_ct = finite[finite > (mn + 1e-6)] if (mn >= -1e-4 and np.mean(finite <= mn + 1e-6) > 0.2) else finite
        if nz_ct.size < 32:
            nz_ct = finite
        wl_auto, ww_auto = _pct_wl_ww(nz_ct, 1.0, 99.0)
        wl_hi, ww_hi = _pct_wl_ww(nz_ct, 5.0, 95.0)
        # For [0, 1] normalized CT, full [0,1] (WL=0.5, WW=1.0) or P1-99 foreground gives crisp contrast
        default_wl, default_ww = (0.5, 1.0) if (mn >= -1e-4 and mx <= 1.0001 and full_span >= 0.25) else (wl_auto, ww_auto)
        return {
            "modality": "CT",
            "intensity_units": "normalized",
            "hu_verified": False,
            "wl_center": round(default_wl, 6),
            "wl_width": round(default_ww, 6),
            "default_preset_id": "ct_norm_full" if (default_wl == 0.5 and default_ww == 1.0) else "ct_norm_auto",
            "presets": [
                {"id": "ct_norm_full", "label": "全范围 (归一化CT)", "wl": wl_full, "ww": ww_full},
                {"id": "ct_norm_auto", "label": "自动对比 (P1-99)", "wl": wl_auto, "ww": ww_auto},
                {"id": "ct_norm_hi", "label": "软组织增强 (P5-95)", "wl": wl_hi, "ww": ww_hi},
            ],
        }

    # For MRI: exclude exact-zero background padding ONLY on non-negative raw MRI;
    # keep all finite voxels on Z-score normalized MRI (which has negative anatomical intensities)!
    if mod == "MR":
        if mn >= -1e-4:
            nz = finite[finite > 1e-6]
            if nz.size < 32:
                nz = finite
        else:
            nz = finite
        wl_auto, ww_auto = _pct_wl_ww(nz, 1.0, 99.0)
        wl_wide, ww_wide = _pct_wl_ww(nz, 0.5, 99.5)
        wl_hi, ww_hi = _pct_wl_ww(nz, 5.0, 95.0)
        return {
            "modality": "MR",
            "intensity_units": "zscore" if mn < -1e-4 else "arbitrary",
            "hu_verified": False,
            "wl_center": wl_auto,
            "wl_width": ww_auto,
            "default_preset_id": "mr_auto",
            "presets": [
                {"id": "mr_auto", "label": "自动 (P1-99)", "wl": wl_auto, "ww": ww_auto},
                {"id": "mr_wide", "label": "宽窗 (P0.5-99.5)", "wl": wl_wide, "ww": ww_wide},
                {"id": "mr_hi", "label": "高对比 (P5-95)", "wl": wl_hi, "ww": ww_hi},
                {"id": "mr_full", "label": "全动态范围", "wl": wl_full, "ww": ww_full},
            ],
        }

    # Ultrasound (preserve true raw grayscale contrast!)
    nz_us = finite[finite > 1e-6] if (mn >= -1e-4 and np.mean(finite <= 1e-6) > 0.35) else finite
    if nz_us.size < 32:
        nz_us = finite
    wl_auto, ww_auto = _pct_wl_ww(nz_us, 1.0, 99.0)
    wl_hi, ww_hi = _pct_wl_ww(nz_us, 5.0, 95.0)
    wl_lesion, ww_lesion = _pct_wl_ww(nz_us, 10.0, 90.0)
    use_full = mx <= 255.5 and mn >= -1e-4 and full_span >= 16.0
    return {
        "modality": "US",
        "intensity_units": "grayscale_u8" if use_full else "arbitrary",
        "hu_verified": False,
        "wl_center": wl_full if use_full else wl_auto,
        "wl_width": ww_full if use_full else ww_auto,
        "default_preset_id": "us_full" if use_full else "us_auto",
        "presets": [
            {"id": "us_full", "label": "原始全灰阶", "wl": wl_full, "ww": ww_full},
            {"id": "us_auto", "label": "自动 (P1-99)", "wl": wl_auto, "ww": ww_auto},
            {"id": "us_hi", "label": "高对比 (P5-95)", "wl": wl_hi, "ww": ww_hi},
            {"id": "us_lesion", "label": "病灶增强", "wl": wl_lesion, "ww": ww_lesion},
        ],
    }


def plane_row_col_spacings(plane: str, zooms: Tuple[float, float, float]) -> Tuple[float, float]:
    """Return `(row_spacing_mm, col_spacing_mm)` after `np.rot90` of a canonical `(X, Y, Z)` slice.

    - axial:    `rot90(vol[:, :, z])` -> shape `(ny, nx)` -> rows=Y (`dy`), cols=X (`dx`)
    - coronal:  `rot90(vol[:, y, :])` -> shape `(nz, nx)` -> rows=Z (`dz`), cols=X (`dx`)
    - sagittal: `rot90(vol[x, :, :])` -> shape `(nz, ny)` -> rows=Z (`dz`), cols=Y (`dy`)
    """
    dx = float(zooms[0]) if (len(zooms) > 0 and zooms[0] and np.isfinite(zooms[0]) and zooms[0] > 0) else 1.0
    dy = float(zooms[1]) if (len(zooms) > 1 and zooms[1] and np.isfinite(zooms[1]) and zooms[1] > 0) else 1.0
    dz = float(zooms[2]) if (len(zooms) > 2 and zooms[2] and np.isfinite(zooms[2]) and zooms[2] > 0) else 1.0
    p = (plane or "axial").lower()
    if p == "coronal":
        return dz, dx
    if p == "sagittal":
        return dz, dy
    return dy, dx


def compute_physical_slice_dims(
    h: int,
    w: int,
    row_spacing: float,
    col_spacing: float,
    max_dim: int = 768,
) -> Tuple[int, int]:
    """Compute `(out_h, out_w)` preserving true physical aspect ratio `(h*row_spacing)/(w*col_spacing)`."""
    h = max(1, int(h))
    w = max(1, int(w))
    rs = float(row_spacing) if (row_spacing and np.isfinite(row_spacing) and row_spacing > 0) else 1.0
    cs = float(col_spacing) if (col_spacing and np.isfinite(col_spacing) and col_spacing > 0) else 1.0
    ratio = max(1.0 / 12.0, min(12.0, rs / cs))
    if 0.97 <= ratio <= 1.03:
        return h, w

    if ratio > 1.0:
        out_w = w
        out_h = max(1, int(round(h * ratio)))
    else:
        out_h = h
        out_w = max(1, int(round(w / ratio)))

    peak = max(out_h, out_w)
    if max_dim > 0 and peak > max_dim:
        scale = float(max_dim) / float(peak)
        out_h = max(1, int(round(out_h * scale)))
        out_w = max(1, int(round(out_w * scale)))
    return out_h, out_w


def resample_slice_arrays_physical(
    gray_u8: Optional[np.ndarray],
    mask_2d: Optional[np.ndarray],
    plane: str,
    zooms: Tuple[float, float, float],
    max_dim: int = 768,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Resample 2D grayscale (bilinear) and discrete mask (nearest) to isotropic physical aspect ratio."""
    ref = gray_u8 if gray_u8 is not None else mask_2d
    if ref is None or ref.ndim != 2:
        return gray_u8, mask_2d
    h, w = int(ref.shape[0]), int(ref.shape[1])
    row_sp, col_sp = plane_row_col_spacings(plane, zooms)
    out_h, out_w = compute_physical_slice_dims(h, w, row_sp, col_sp, max_dim=max_dim)
    if out_h == h and out_w == w:
        return gray_u8, mask_2d

    from PIL import Image

    out_gray = gray_u8
    if gray_u8 is not None:
        out_gray = np.asarray(
            Image.fromarray(gray_u8, mode="L").resize((out_w, out_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    out_mask = mask_2d
    if mask_2d is not None:
        out_mask = np.asarray(
            Image.fromarray(mask_2d.astype(np.int32, copy=False), mode="I").resize(
                (out_w, out_h), Image.Resampling.NEAREST
            ),
            dtype=mask_2d.dtype,
        )
    return out_gray, out_mask
