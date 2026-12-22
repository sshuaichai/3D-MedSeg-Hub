"""
Embedded Local Workstation HTTP Server for 3D MedSeg Hub v3.0 (stdlib only).

Binds strictly to `127.0.0.1:0` (random free port), serves the static
Codex/Astra-designed `frontend/` bundle, provides fast PNG slice & PBR 3D
endpoints, and manages Docker/local segmentation jobs, de-identified/transparent
exports, public model hub operations, SQLite history, and shortcut sync.
"""

from __future__ import annotations

import copy
import io
import json
import math
import mimetypes
import os
import shutil
import threading
import time
import urllib.parse
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import nibabel as nib
import numpy as np
from PIL import Image

from analysis import (
    compute_clinical_biomarkers,
    compute_mask_statistics,
    export_statistics_to_csv,
    export_statistics_to_excel,
    export_statistics_to_json,
)
from app_paths import resolve_config_paths, resolve_data_root
from app_updater import AppUpdater
from case_store import CaseStore
from gallery_manager import GalleryManager
from palettes import DEFAULT_PALETTE_ID, PUBLICATION_PALETTES, build_palette_lut, color_for_label_id, list_palettes_payload, normalize_hex_color
from engines import CADSEngine, GenericNNUNetEngine, MONAIEngine, TotalSegmentatorEngine, UltrasoundONNXEngine
from image_io import inspect_input_path, load_or_convert_to_nifti
from mesh_export import export_binary_masks, export_mask_to_meshes
from privacy_export import (
    export_transparent_overlay_pngs,
    render_mask_rgba_slice,
    save_deidentified_nifti_mask,
)
from report_generator import LABEL_LUT, generate_html_report, label_ids_to_lut_indices
from label_composer import (
    compose_multi_task_outputs,
    derive_default_label_filename,
    derive_nnunet_case_id,
    export_separate_class_masks,
)
from batch_io import (
    DICOM_EXTS,
    IMAGE_2D_EXTS,
    VOLUME_EXTS,
    organize_batch_labels,
    organize_batch_labels_clean,
    scan_medical_folder,
    scan_medical_folder_bounded,
    should_skip_existing_case,
)
from label_registry import LabelRegistry, resolve_honest_preview
from windowing import compute_modality_windowing, detect_hu_ct, resample_slice_arrays_physical
from runtime_manager import detect_host_hardware
from download_utils import DownloadCancelledError, is_forbidden_model
from weight_manager import SyncConfigError, WeightManager


class _BadRequestError(ValueError):
    """Raised when HTTP query or body parameters fail numeric/range validation."""


class _StalePreviewError(Exception):
    """Raised when an out-of-order or cancelled preview attempt loses the server preview token."""


def _parse_int_param(qs: Dict[str, List[str]], key: str, default: int, min_val: Optional[int] = None, max_val: Optional[int] = None) -> int:
    raw = str((qs.get(key) or [str(default)])[0]).strip()
    try:
        val = int(raw)
    except Exception as exc:
        raise _BadRequestError(f"无效整数参数 {key}={raw!r}") from exc
    if min_val is not None and val < min_val:
        raise _BadRequestError(f"参数 {key} 超出下限 ({val} < {min_val})")
    if max_val is not None and val > max_val:
        raise _BadRequestError(f"参数 {key} 超出上限 ({val} > {max_val})")
    return val


def _parse_float_param(
    qs: Dict[str, List[str]],
    key: str,
    default: float,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    raw = str((qs.get(key) or [str(default)])[0]).strip()
    try:
        val = float(raw)
    except Exception as exc:
        raise _BadRequestError(f"无效数值参数 {key}={raw!r}") from exc
    if not math.isfinite(val):
        raise _BadRequestError(f"参数 {key} 必须为有限数值")
    if strictly_positive and val <= 0.0:
        raise _BadRequestError(f"参数 {key} 必须大于 0")
    if min_val is not None and val < min_val:
        raise _BadRequestError(f"参数 {key} 超出下限 ({val} < {min_val})")
    if max_val is not None and val > max_val:
        raise _BadRequestError(f"参数 {key} 超出上限 ({val} > {max_val})")
    return val
from vtk_renderer import OfflineVTKRenderer
from worker_runner import FatalRuntimeError, _can_use_local_runtime, execute_engine_job, preflight_engine_runtime


def _enrich_docker_status(state: "WorkstationState", docker_info: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(docker_info or {})
    fallback_cfg = bool((state.app_config.get("docker") or {}).get("fallback_to_local_gpu", True))
    local_ready = False
    local_env = ""
    if not out.get("daemon_running") and fallback_cfg:
        cache_p = Path(state.project_root) / "cache" / "runtime_probe.json"
        cached_rts: List[Dict[str, Any]] = []
        needs_bg_refresh = True
        if cache_p.is_file():
            try:
                raw_c = json.loads(cache_p.read_text(encoding="utf-8"))
                cached_rts = [r for r in (raw_c.get("runtimes") or []) if Path(r.get("executable", "")).exists()]
                needs_bg_refresh = (time.time() - float(raw_c.get("timestamp", 0))) >= 3600.0
            except Exception:
                cached_rts = []
                needs_bg_refresh = True
        if cached_rts:
            from runtime_manager import resolve_engine_python

            for probe_eid in ("totalsegmentator", "monai", "cads", "custom_nnunet"):
                try:
                    py_info = resolve_engine_python(probe_eid, app_config=state.app_config, runtimes=cached_rts)
                    if py_info.get("executable") and not py_info.get("warning"):
                        local_ready = True
                        local_env = f"local-fallback:{py_info.get('env_name', py_info['executable'])}"
                        break
                except Exception:
                    continue
        if needs_bg_refresh and not getattr(state, "_bg_probe_started", False):
            # Non-blocking background refresh so /api/bootstrap NEVER stalls on stale/missing runtime_probe.json
            def _bg_probe() -> None:
                try:
                    from runtime_manager import discover_python_runtimes

                    discover_python_runtimes(app_config=state.app_config, cache_path=cache_p, force_refresh=True)
                except Exception:
                    pass

            state._bg_probe_started = True
            threading.Thread(target=_bg_probe, daemon=True).start()
    out["local_fallback_enabled"] = fallback_cfg
    out["local_fallback_ready"] = local_ready
    out["local_fallback_detail"] = local_env
    if not out.get("daemon_running") and local_ready:
        out["guidance"] = (
            "Docker Desktop 未启动，已自动启用本机 GPU/Python 引擎回退（可直接分割与批量处理）；"
            "如需完全容器隔离，请启动 Docker Desktop 后点击「重新检测」。"
        )
    return out


def _resolve_roi_label_ids(label_map: Dict[int, Dict[str, Any]], roi_subset: List[str]) -> Set[int]:
    """Match requested `roi_subset` keys against `label_map` keys/en/zh names (case-insensitive)."""
    wanted = {str(x).strip().lower() for x in (roi_subset or []) if str(x).strip()}
    if not wanted or not label_map:
        return set()
    matched: Set[int] = set()
    for lid, info in label_map.items():
        if not isinstance(info, dict):
            candidates = {str(info).strip().lower()}
        else:
            candidates = {
                str(info.get("key") or "").strip().lower(),
                str(info.get("en") or "").strip().lower(),
                str(info.get("en") or "").strip().lower().replace(" ", "_"),
                str(info.get("zh") or "").strip().lower(),
            }
        candidates.discard("")
        if candidates & wanted:
            matched.add(int(lid))
    return matched


def _filter_mask_file_by_roi(mask_path: Path, out_path: Path, keep_ids: Set[int]) -> Path:
    """Write a filtered mask retaining only label IDs in `keep_ids` (0 elsewhere)."""
    nii = nib.load(str(mask_path))
    arr = np.rint(nii.get_fdata()).astype(np.int32)
    filtered = np.where(np.isin(arr, list(keep_ids)), arr, 0).astype(np.int16)
    out_nii = nib.Nifti1Image(filtered, nii.affine, nii.header.copy())
    out_nii.set_data_dtype(np.int16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_nii, str(out_path))
    return out_path


def _render_pbr_3d(
    mask_data: Optional[np.ndarray],
    volume_data: Optional[np.ndarray],
    azimuth_deg: float = 28.0,
    elevation_deg: float = 15.0,
    mode: str = "surface",
    material: str = "glass",
    ambient: float = 0.32,
    visible_labels: Optional[Set[int]] = None,
    size: int = 340,
) -> bytes:
    """Fast pure-NumPy PBR-inspired 3D multi-organ studio renderer (glass/matte/metal + Fresnel rim)."""
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    # Deep viewport background #030609
    canvas[..., 0] = 3
    canvas[..., 1] = 6
    canvas[..., 2] = 9
    canvas[..., 3] = 255

    if mode == "mip" and volume_data is not None:
        step = max(1, max(volume_data.shape) // 112)
        small = volume_data[::step, ::step, ::step]
        az = azimuth_deg % 360.0
        if 45 <= az < 135 or 225 <= az < 315:
            mip = np.max(small, axis=0)
        elif abs(elevation_deg) > 45:
            mip = np.max(small, axis=2)
        else:
            mip = np.max(small, axis=1)
        mip = np.rot90(mip)
        p05, p99 = float(np.percentile(mip, 5)), float(np.percentile(mip, 99.5))
        norm = np.clip((mip - p05) / max(p99 - p05, 1e-3), 0.0, 1.0)
        g = (norm * 255.0).astype(np.uint8)
        rgb = np.stack([np.clip(g * 0.85, 0, 255), g, np.clip(g * 1.08, 0, 255)], axis=-1).astype(np.uint8)
        im = Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    if mask_data is None or not np.any(mask_data > 0):
        buf = io.BytesIO()
        Image.fromarray(canvas, mode="RGBA").save(buf, format="PNG")
        return buf.getvalue()

    arr = mask_data
    if visible_labels is not None:
        arr = np.where(np.isin(arr, list(visible_labels)), arr, 0)

    factor = max(1, (max(arr.shape) + 127) // 128)
    if factor > 1:
        arr = arr[::factor, ::factor, ::factor]

    fg = arr > 0
    if not np.any(fg):
        buf = io.BytesIO()
        Image.fromarray(canvas, mode="RGBA").save(buf, format="PNG")
        return buf.getvalue()

    # Fast 6-neighbor surface shell extraction
    padded = np.pad(fg, 1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1, 1:-1]
        & padded[:-2, 1:-1, 1:-1]
        & padded[2:, 1:-1, 1:-1]
        & padded[1:-1, :-2, 1:-1]
        & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, 1:-1, :-2]
        & padded[1:-1, 1:-1, 2:]
    )
    surface = fg & (~interior)
    sc = np.argwhere(surface)
    if len(sc) == 0:
        sc = np.argwhere(fg)

    # Approximate outward normals via local density gradient on padded float mask
    gx = padded[2:, 1:-1, 1:-1].astype(np.float32) - padded[:-2, 1:-1, 1:-1].astype(np.float32)
    gy = padded[1:-1, 2:, 1:-1].astype(np.float32) - padded[1:-1, :-2, 1:-1].astype(np.float32)
    gz = padded[1:-1, 1:-1, 2:].astype(np.float32) - padded[1:-1, 1:-1, :-2].astype(np.float32)
    nx_a = -gx[sc[:, 0], sc[:, 1], sc[:, 2]]
    ny_a = -gy[sc[:, 0], sc[:, 1], sc[:, 2]]
    nz_a = -gz[sc[:, 0], sc[:, 1], sc[:, 2]]
    normals = np.stack([nx_a, ny_a, nz_a], axis=-1)
    nlen = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(nlen, 1e-4))
    labels = arr[sc[:, 0], sc[:, 1], sc[:, 2]]

    if len(sc) > 55000:
        step = max(1, len(sc) // 55000)
        sc = sc[::step]
        labels = labels[::step]
        normals = normals[::step]

    center = np.array(arr.shape, dtype=np.float32) / 2.0
    pts = (sc.astype(np.float32) - center[None, :]) / max(float(max(arr.shape)), 1.0)

    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    cz, sz = np.cos(az), np.sin(az)
    cx, sx = np.cos(el), np.sin(el)

    def _rot(v: np.ndarray) -> np.ndarray:
        x1 = v[:, 0] * cz - v[:, 1] * sz
        y1 = v[:, 0] * sz + v[:, 1] * cz
        z1 = v[:, 2]
        y2 = y1 * cx - z1 * sx
        z2 = y1 * sx + z1 * cx
        return np.stack([x1, y2, z2], axis=-1)

    rp = _rot(pts)
    rn = _rot(normals)

    px = np.clip(((rp[:, 0] * 1.28 + 0.5) * (size - 1)).astype(np.int32), 0, size - 1)
    py = np.clip(((-rp[:, 1] * 0.0 - rp[:, 2] * 1.28 + 0.5) * (size - 1)).astype(np.int32), 0, size - 1)
    depth = rp[:, 1]

    order = np.argsort(depth)[::-1]
    px, py, labels, rn, depth = px[order], py[order], labels[order], rn[order], depth[order]

    # PBR-inspired lighting (key light + rim Fresnel + specular)
    key_dir = np.array([0.45, -0.78, 0.42], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)
    view_dir = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    half_vec = key_dir + view_dir
    half_vec /= np.linalg.norm(half_vec)

    ndotl = np.clip(np.sum(rn * key_dir[None, :], axis=1), 0.0, 1.0)
    ndotv = np.clip(np.sum(rn * view_dir[None, :], axis=1), 0.0, 1.0)
    fresnel = (1.0 - ndotv) ** 2.6
    spec_raw = np.clip(np.sum(rn * half_vec[None, :], axis=1), 0.0, 1.0)

    base_rgb = LABEL_LUT[label_ids_to_lut_indices(labels)].astype(np.float32) / 255.0
    amb = float(max(0.1, min(0.8, ambient)))

    if material == "metal":
        spec = (spec_raw ** 26.0) * 0.95
        lit = base_rgb * (amb + 0.85 * ndotl)[:, None] + spec[:, None] * (0.55 + 0.45 * base_rgb) + (fresnel * 0.25)[:, None] * np.array([0.46, 0.60, 1.0])
    elif material == "matte":
        spec = (spec_raw ** 6.0) * 0.14
        lit = base_rgb * (amb + 0.78 * ndotl)[:, None] + spec[:, None]
    else:  # "glass" default (translucent crystal + cyan rim glow)
        spec = (spec_raw ** 18.0) * 0.75
        rim_col = np.array([0.26, 0.90, 0.94], dtype=np.float32)
        lit = base_rgb * (amb + 0.55 * ndotl)[:, None] + (fresnel * 0.58)[:, None] * rim_col + spec[:, None] * np.array([0.92, 0.98, 1.0])

    dmin, dmax = float(depth.min()), float(depth.max())
    depth_ao = 0.72 + 0.28 * (1.0 - np.clip((depth - dmin) / max(dmax - dmin, 1e-4), 0.0, 1.0))
    rgb_u8 = np.clip(lit * depth_ao[:, None] * 255.0, 0, 255).astype(np.uint8)

    # Splat 2x2 pixel points to avoid sparse holes
    canvas[py, px, :3] = rgb_u8
    py2 = np.clip(py + 1, 0, size - 1)
    px2 = np.clip(px + 1, 0, size - 1)
    canvas[py2, px, :3] = rgb_u8
    canvas[py, px2, :3] = rgb_u8

    buf = io.BytesIO()
    Image.fromarray(canvas, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


_DEMO_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "demo_manifest.json": {
        "demo_id": "ct_thorax_ribfrac",
        "modality": "ct",
        "title": "CT 胸腹全景 92 结构 (RibFrac10)",
        "subtitle": "TotalSegmentator v2 1.5mm 薄层实测：双肺、心脏、大血管、肝脾肾及脊柱肋骨 3D 建模。",
        "model_id": "ts_total",
        "preview_url": "/assets/model_previews/whole_body.png",
        "order": 10,
    },
    "demo_ct_abdomen_pelvis_manifest.json": {
        "demo_id": "ct_abdomen_pelvis",
        "modality": "ct",
        "title": "CT 胸腹盆腔 106 结构 (AMOS22)",
        "subtitle": "真实公开 AMOS22 胸腹盆腔 CT（TotalSegmentator 106 结构实测，含髂血管与骨盆肌群）。",
        "model_id": "ts_total",
        "preview_url": "/assets/public_samples/public_ct_amos_3d.png",
        "order": 11,
    },
    "demo_ct_liver_segments_manifest.json": {
        "demo_id": "ct_liver_segments",
        "modality": "ct",
        "title": "CT 肝脏 Couinaud 八段 (S1–S8 实测)",
        "subtitle": "TotalSegmentator liver_segments 真实推理：精细划分外科肝段 S1–S8。",
        "model_id": "ts_liver_segments",
        "preview_url": "/assets/public_samples/public_ct_liver_segments_3d.png",
        "order": 12,
    },
    "demo_ct_liver_vessels_manifest.json": {
        "demo_id": "ct_liver_vessels",
        "modality": "ct",
        "title": "CT 肝内血管与肿瘤 (TotalSegmentator 实测)",
        "subtitle": "真实公开 AMOS22 腹部 CT + TotalSegmentator liver_vessels 实测：肝静脉/门静脉分支 3D 重建。",
        "model_id": "ts_liver_vessels",
        "preview_url": "/assets/public_samples/public_ct_liver_vessels_3d.png",
        "order": 13,
    },
    "demo_ct_lung_vessels_manifest.json": {
        "demo_id": "ct_lung_vessels",
        "modality": "ct",
        "title": "CT 肺血管 + 气管支气管 (TotalSegmentator 实测)",
        "subtitle": "真实公开胸部 CT + TotalSegmentator lung_vessels 实测：肺动静脉与气管支气管树 3D 重建。",
        "model_id": "ts_lung_vessels",
        "preview_url": "/assets/public_samples/public_ct_lung_vessels_fusion.png",
        "order": 14,
    },
    "demo_ct_kits23_renal_manifest.json": {
        "demo_id": "ct_kits23_renal",
        "modality": "ct",
        "title": "CT 肾实质 + 肾肿瘤 + 肾囊肿 (KiTS23)",
        "subtitle": "真实公开 KiTS23 增强肾脏 CT（双肾实质、肾肿瘤与肾囊肿 3 类病灶 3D 建模）。",
        "model_id": "kits23_kidney_tumor",
        "preview_url": "/assets/public_samples/public_ct_kits23_3d.png",
        "order": 16,
    },
    "demo_ct_synapse_abdomen_manifest.json": {
        "demo_id": "ct_synapse_abdomen",
        "modality": "ct",
        "title": "CT 腹部 8 脏器金标准 (Synapse / BTCV)",
        "subtitle": "真实公开 Synapse/BTCV 腹部 CT（肝/脾/双肾/胆囊/胰腺/胃/主动脉 8 脏器 3D 重建）。",
        "model_id": "nnunet_synapse_180",
        "preview_url": "/assets/public_samples/public_ct_synapse_3d.png",
        "order": 17,
    },
    "demo_mri_manifest.json": {
        "demo_id": "mri_brats_4seq",
        "modality": "mri",
        "title": "MRI 脑胶质瘤 4 序列 (BraTS2023)",
        "subtitle": "FLAIR / T1 / T1Gd / T2 四通道一键切换 + 三区肿瘤（坏死/水肿/增强）+ 透明脑壳 3D。",
        "model_id": "monai_brats_mri",
        "preview_url": "/assets/public_samples/public_mri_brats_3d.png",
        "order": 20,
    },
    "demo_mri_amos_abdomen_manifest.json": {
        "demo_id": "mri_amos_abdomen",
        "modality": "mri",
        "title": "MRI 腹部 30 器官 (TotalSegmentator MRI)",
        "subtitle": "真实公开 AMOS22 腹部 3D MRI + TotalSegmentator total_mr 高清 50 器官模型实测。",
        "model_id": "ts_total_mr",
        "preview_url": "/assets/public_samples/public_mri_abdomen_3d.png",
        "order": 22,
    },
    "demo_mri_vertebrae_mr_manifest.json": {
        "demo_id": "mri_vertebrae_mr",
        "modality": "mri",
        "title": "MRI 脊柱椎体分区 (TotalSegmentator MRI 实测)",
        "subtitle": "真实公开 AMOS22 腹部/腰椎 MRI + TotalSegmentator vertebrae_mr 实测：胸腰骶椎逐节 3D 标注。",
        "model_id": "ts_vertebrae_mr",
        "preview_url": "/assets/public_samples/public_mri_vertebrae_mr_fusion.png",
        "order": 23,
    },
    "demo_mri_acdc_cardiac_manifest.json": {
        "demo_id": "mri_acdc_cardiac",
        "modality": "mri",
        "title": "MRI 心脏短轴心腔 (ACDC 右室/心肌/左室)",
        "subtitle": "真实公开 ACDC 心脏短轴电影 MRI（右室腔 RV、左室心肌 MYO、左室腔 LV 三维重建）。",
        "model_id": "ts_total_mr",
        "preview_url": "/assets/public_samples/public_mri_acdc_cardiac_3d.png",
        "order": 24,
    },
    "demo_us_manifest.json": {
        "demo_id": "us_busi_benign",
        "modality": "us",
        "title": "超声 · 乳腺良性结节 (BUSI 公开库)",
        "subtitle": "真实公开 BUSI 乳腺超声影像 + 边界清晰良性占位 GT 掩膜叠加。",
        "model_id": "us_busi_breast",
        "preview_url": "/assets/public_samples/public_us_busi_fusion.png",
        "order": 30,
    },
    "demo_us_busi_malignant_manifest.json": {
        "demo_id": "us_busi_malignant",
        "modality": "us",
        "title": "超声 · 乳腺恶性肿瘤 (BUSI 公开库)",
        "subtitle": "真实公开 BUSI 乳腺恶性病灶超声（形态不规则、后方声影 + 专家标注边界）。",
        "model_id": "us_busi_breast",
        "preview_url": "/assets/public_samples/public_us_busi_malignant_fusion.png",
        "order": 31,
    },
    "demo_us_busi_hf_onnx_manifest.json": {
        "demo_id": "us_busi_hf_onnx",
        "modality": "us",
        "title": "超声 · 乳腺病灶 U-Net (Hugging Face ONNX 实测)",
        "subtitle": "真实公开 BUSI 乳腺超声 + Hugging Face ResNet34-UNet ONNX 实时推理实测（MIT 轻量小模型）。",
        "model_id": "us_busi_breast",
        "preview_url": "/assets/public_samples/public_us_busi_hf_onnx_fusion.png",
        "order": 32,
    },
    "demo_us_camus_cardiac_manifest.json": {
        "demo_id": "us_camus_cardiac",
        "modality": "us",
        "title": "超声 · 心脏四腔心 4CH (CAMUS ONNX 实测)",
        "subtitle": "真实 CAMUS 4CH 15帧心动周期 + Augmented-CAMUS ONNX 实时推理（LV Dice 0.99 / 心肌 0.96）。",
        "model_id": "us_camus_cardiac",
        "preview_url": "/assets/public_samples/public_us_camus_cardiac_fusion.png",
        "order": 33,
    },
    "demo_us_camus_2ch_cardiac_manifest.json": {
        "demo_id": "us_camus_2ch_cardiac",
        "modality": "us",
        "title": "超声 · 心尖两腔心 2CH (CAMUS ONNX 实测)",
        "subtitle": "真实公开 CAMUS 2CH 15帧心动周期 + Augmented-CAMUS ONNX 实时分割（左心室腔 + 心肌）。",
        "model_id": "us_camus_cardiac",
        "preview_url": "/assets/public_samples/public_us_camus_2ch_fusion.png",
        "order": 34,
    },
    "demo_us_camus_gt3_manifest.json": {
        "demo_id": "us_camus_gt3",
        "modality": "us",
        "title": "超声 · 心脏四腔心三结构 (LV/心肌/左房)",
        "subtitle": "真实 CAMUS 4CH 15帧心动周期超声 + 专家标注三结构（左心室腔、心肌、左心房）。",
        "model_id": "us_camus_cardiac",
        "preview_url": "/assets/public_samples/public_us_camus_gt3_fusion.png",
        "order": 35,
    },
    "demo_us_echonet_lv_manifest.json": {
        "demo_id": "us_echonet_lv",
        "modality": "us",
        "title": "超声 · 心尖四腔左室 (EchoNet ONNX 实测)",
        "subtitle": "真实 CAMUS 4CH 心动周期 + EchoNet-Dynamic ONNX 实时左室腔分割（Dice 0.85）。",
        "model_id": "us_echonet_dynamic",
        "preview_url": "/assets/public_samples/public_us_echonet_lv_fusion.png",
        "order": 36,
    },
}


def _resolve_demo_path(raw_val: Any, project_root: Path) -> Optional[Path]:
    """Resolve portable relative or legacy SegTool/3D-MedSeg-Hub demo paths strictly inside project_root."""
    s = str(raw_val or "").strip()
    if not s:
        return None
    root_res = Path(project_root).resolve()
    p = Path(s)
    cand: Optional[Path] = None
    if not p.is_absolute():
        cand = (root_res / p).resolve()
    else:
        norm = s.replace("\\", "/")
        for marker in ("/SegTool/", "/3D-MedSeg-Hub/"):
            idx = norm.lower().find(marker.lower())
            if idx >= 0:
                rel = norm[idx + len(marker):].lstrip("/")
                cand = (root_res / rel).resolve()
                break
        if cand is None:
            cand = p.resolve()
    try:
        cand.relative_to(root_res)
    except ValueError:
        return None
    return cand


def _list_public_demos(samples_root: Path) -> List[Dict[str, Any]]:
    """Discover all staged public demo manifests cleanly, ordered by clinical showcase priority."""
    out: List[Dict[str, Any]] = []
    if not samples_root.exists():
        return out
    project_root = samples_root.parent
    for mp in sorted(samples_root.glob("demo*_manifest.json")):
        try:
            raw = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        deid_p = _resolve_demo_path(raw.get("deidentified_mask_path") or raw.get("overlay_mask_path") or "", project_root)
        if deid_p is None or not deid_p.is_file():
            continue
        dflt = _DEMO_DEFAULTS.get(mp.name, {})
        raw_mod = str(raw.get("modality") or dflt.get("modality") or "ct").strip().lower()
        norm_mod = "mri" if raw_mod.startswith("mr") else ("us" if raw_mod.startswith("us") else "ct")
        stats_list = raw.get("stats") or raw.get("statistics") or []
        lm_raw = raw.get("label_map") or {}
        demo_id = str(raw.get("demo_id") or dflt.get("demo_id") or mp.stem.replace("_manifest", ""))
        out.append(
            {
                "demo_id": demo_id,
                "manifest_name": mp.name,
                "modality": norm_mod,
                "title": str(raw.get("title") or dflt.get("title") or demo_id),
                "subtitle": str(raw.get("subtitle") or dflt.get("subtitle") or ""),
                "model_id": str(raw.get("model_id") or dflt.get("model_id") or ""),
                "preview_url": str(raw.get("preview_url") or dflt.get("preview_url") or ""),
                "structures_count": int(raw.get("structures_count") or len(stats_list) or len(lm_raw)),
                "has_sequences": bool(raw.get("sequences")),
                "order": int(dflt.get("order", 99)),
            }
        )
    out.sort(key=lambda x: (x["order"], x["demo_id"]))
    return out


class HubState:
    """Thread-safe shared state for the embedded desktop HTTP server."""

    def __init__(self, project_root: Path, mode_override: Optional[str] = None):
        self.project_root = Path(project_root).resolve()
        self.data_root = resolve_data_root(self.project_root)
        self.frontend_dir = self.project_root / "frontend"
        read_cfg_p, write_cfg_p = resolve_config_paths(self.project_root, self.data_root)
        self.config_path = write_cfg_p
        self.app_config: Dict[str, Any] = json.loads(read_cfg_p.read_text(encoding="utf-8"))
        if mode_override:
            self.app_config["execution_mode"] = mode_override

        self.weights_ts = (self.data_root / self.app_config["paths"]["totalsegmentator_weights"]).resolve()
        self.weights_cads = (self.data_root / self.app_config["paths"]["cads_weights"]).resolve()
        self.weights_monai = (self.data_root / self.app_config["paths"].get("monai_weights", "./weights/monai")).resolve()
        self.weights_custom = (self.data_root / self.app_config["paths"]["custom_nnunet_weights"]).resolve()
        self.weights_us = (self.data_root / self.app_config["paths"].get("ultrasound_weights", "./weights/ultrasound")).resolve()
        self.outputs_root = (self.data_root / self.app_config["paths"]["outputs_root"]).resolve()
        self.cache_root = (self.data_root / self.app_config["paths"]["cache_root"]).resolve()
        self.records_root = (self.data_root / self.app_config["paths"].get("records_root", "./records")).resolve()
        self.samples_root = (self.project_root / "sample_cases").resolve()
        for d in (self.weights_ts, self.weights_cads, self.weights_monai, self.weights_custom, self.weights_us, self.outputs_root, self.cache_root, self.records_root, self.config_path.parent):
            d.mkdir(parents=True, exist_ok=True)

        def _opt_src(rel: Optional[str]) -> Optional[Path]:
            s = (rel or "").strip()
            return (self.project_root / s).resolve() if s else None

        self.engines = {
            "totalsegmentator": TotalSegmentatorEngine(self.weights_ts, _opt_src(self.app_config.get("external_codebases", {}).get("totalsegmentator_src")), self.project_root),
            "cads": CADSEngine(self.weights_cads, _opt_src(self.app_config.get("external_codebases", {}).get("cads_src")), self.project_root),
            "monai": MONAIEngine(self.weights_monai, _opt_src(self.app_config.get("external_codebases", {}).get("monai_src")), self.project_root),
            "custom_nnunet": GenericNNUNetEngine(self.weights_custom, project_root=self.project_root),
            "ultrasound_onnx": UltrasoundONNXEngine(self.weights_us, project_root=self.project_root),
        }
        self.weight_manager = WeightManager(self.project_root, self.app_config, self.engines, data_root=self.data_root)
        self.app_updater = AppUpdater(self.project_root, self.data_root, self.app_config)
        self.case_store = CaseStore(self.records_root / "cases.db")

        # Viewer state
        self.lock = threading.Lock()
        self.current_input_path: Optional[Path] = None
        self.current_working_nifti: Optional[Path] = None
        self.current_mask_path: Optional[Path] = None
        self.current_deid_mask_path: Optional[Path] = None
        self.current_context_nifti: Optional[Path] = None
        self.current_io_meta: Dict[str, Any] = {}
        self.volume: Optional[np.ndarray] = None
        self.mask: Optional[np.ndarray] = None
        self.affine: np.ndarray = np.eye(4)
        self.zooms: Tuple[float, float, float] = (1.0, 1.0, 1.0)
        self.label_map: Dict[int, Dict[str, str]] = {}
        self.stats_rows: List[Dict[str, Any]] = []
        self.biomarkers: Dict[str, Any] = {}
        self.last_output_dir: Optional[str] = None
        self.last_excel_path: Optional[str] = None
        self.last_html_path: Optional[str] = None
        self.last_transparent_dir: Optional[str] = None
        self.last_mesh_dir: Optional[str] = None
        self.last_blender_script: Optional[str] = None
        self.vtk_renderer = OfflineVTKRenderer()
        self.gallery = GalleryManager(self.project_root, vtk_renderer=self.vtk_renderer)
        self.label_registry = LabelRegistry(self.project_root)
        self.active_palette: str = DEFAULT_PALETTE_ID
        self.custom_label_colors: Dict[str, str] = {}
        self.upgrade_in_progress: bool = False
        self.upgrade_launched: bool = False
        self.upgrade_exited: bool = False
        self.upgrade_attempt_id: int = 0
        self.shutdown_for_upgrade: bool = False

        # Active job state
        self.job_status: Dict[str, Any] = {"state": "idle", "progress": 0, "message": "就绪"}
        self.active_runner: Any = None
        self.dl_status: Dict[str, Any] = {"state": "idle", "job_id": "", "model_id": "", "progress": 0, "message": ""}
        self.dl_cancel: bool = False
        # One-click download-all state
        self.dl_all_status: Dict[str, Any] = {"state": "idle", "progress": 0, "done": 0, "total": 0, "skipped": 0, "failed": 0, "current": "", "message": ""}
        self.dl_all_cancel: bool = False
        # Batch folder state
        self.batch_status: Dict[str, Any] = {"state": "idle", "progress": 0, "message": "未开始批量任务"}
        self.batch_cancel_flag: bool = False
        self.active_batch_runner: Any = None
        self.batch_folder_cases: List[Dict[str, Any]] = []
        # Fast in-memory caches (eliminates repeated PowerShell / NIfTI reload stalls)
        self._vol_cache: Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray, Tuple[float, float, float], Dict[str, Any]]] = {}
        self._mask_cache: Dict[Tuple[str, float], np.ndarray] = {}
        self._meta_cache: Dict[str, Tuple[float, Any]] = {}
        self.current_sequences: List[Dict[str, Any]] = []
        self.current_sequence_key: str = ""
        self.view_generation: int = 0
        self._preview_token: int = 0
        self._browse_allowed_roots: List[Path] = []

    def bump_preview_token(self) -> int:
        with self.lock:
            self._preview_token += 1
            return self._preview_token

    def get_status_snapshot(self, attr: str) -> Dict[str, Any]:
        with self.lock:
            return copy.deepcopy(getattr(self, attr))

    def set_status(self, attr: str, value: Dict[str, Any]) -> None:
        with self.lock:
            setattr(self, attr, copy.deepcopy(value))

    def update_status(self, attr: str, updates: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        with self.lock:
            cur = getattr(self, attr)
            if isinstance(updates, dict):
                cur.update(updates)
            if kwargs:
                cur.update(kwargs)

    def get_models_enriched(self) -> List[Dict[str, Any]]:
        raw = self.weight_manager.list_models_with_status()
        out = []
        standalone_ckpt_tasks = {"ultrasam", "medsam2_us_heart", "ultrasam_fetal_abdomen", "pocus_aorta", "brainssl_onnx"}
        for m in raw:
            item = dict(m)
            if item.get("installed"):
                if item.get("engine") == "custom_nnunet" and str(item.get("task") or "") in standalone_ckpt_tasks:
                    item["status_tier"] = "verified_ready"
                    item["status_label"] = "权重已本地归档（专用脚本）"
                else:
                    item["status_tier"] = "verified_ready"
                    item["status_label"] = "已就绪可运行"
            elif item.get("download_mode") == "totalseg_builtin" or item.get("download_url"):
                item["status_tier"] = "downloadable"
                item["status_label"] = "公开权重可下载"
            else:
                item["status_tier"] = "community_custom"
                item["status_label"] = "社区待配置"
            prev = resolve_honest_preview(item)
            item["preview_url"] = prev["url"]
            item["preview_caption"] = prev["caption"]
            item["preview_kind"] = prev["kind"]
            lmeta = self.label_registry.get_model_labels(item)
            item["label_count"] = lmeta["count"]
            item["label_version"] = lmeta["version"]
            out.append(item)
        return out

    def load_image(
        self,
        path: Path,
        series_uid: Optional[str] = None,
        keep_mask: bool = False,
        expected_preview_token: Optional[int] = None,
    ) -> Dict[str, Any]:
        p_res = Path(path).resolve()
        ckey = None
        if not series_uid and p_res.is_file() and str(p_res).lower().endswith((".nii", ".nii.gz")):
            try:
                ckey = (str(p_res), float(p_res.stat().st_mtime))
            except OSError:
                ckey = None

        cached = self._vol_cache.get(ckey) if ckey else None
        if cached is not None:
            data, affine, zooms, meta = cached
            working_p = p_res
        else:
            if ckey is not None:
                working_p = p_res
                meta = {"modality": "CT" if "ct" in p_res.name.lower() else ("MR" if "mr" in p_res.name.lower() or "brats" in p_res.name.lower() else ("US" if "us" in p_res.name.lower() or "busi" in p_res.name.lower() else "CT")), "hu_verified": False, "wl_center": 40.0, "wl_width": 400.0, "source_kind": "nifti_direct"}
            else:
                conv_out = self.cache_root / f"_loaded_{uuid.uuid4().hex[:6]}.nii.gz"
                working_p, meta = load_or_convert_to_nifti(path, conv_out, series_uid=series_uid)
            nii = nib.as_closest_canonical(nib.load(str(working_p)))
            data = nii.get_fdata(dtype=np.float32)
            if data.ndim == 4:
                data = data[..., 0]
            zooms_r = nii.header.get_zooms()[:3]
            affine = nii.affine.copy()
            zooms = (float(zooms_r[0]), float(zooms_r[1]), float(zooms_r[2]))
            if ckey is not None:
                if len(self._vol_cache) >= 8:
                    self._vol_cache.pop(next(iter(self._vol_cache)), None)
                self._vol_cache[ckey] = (data, affine, zooms, meta)

        # Compute windowing BEFORE acquiring lock so validation + state mutation are strictly atomic
        hu_flag: Optional[bool] = True if meta.get("hu_verified") else (detect_hu_ct(data) if meta.get("source_kind") == "nifti_direct" else None)
        w_info = compute_modality_windowing(data, meta.get("modality", "CT"), hu_verified=hu_flag)
        meta_out = dict(meta)
        meta_out["hu_verified"] = bool(w_info.get("hu_verified", False))
        meta_out["intensity_units"] = str(w_info.get("intensity_units", "arbitrary"))

        with self.lock:
            if expected_preview_token is not None:
                if expected_preview_token != self._preview_token:
                    raise _StalePreviewError("已忽略过期的病例预览请求")
            else:
                self._preview_token += 1
            self.current_input_path = p_res
            self.current_working_nifti = working_p
            self.current_io_meta = meta_out
            self.volume = data
            if not keep_mask:
                self.mask = None
                self.current_mask_path = None
                self.current_deid_mask_path = None
                self.current_context_nifti = None
                self.label_map = {}
                self.stats_rows = []
                self.biomarkers = {}
                self.current_sequences = []
                self.current_sequence_key = ""
            self.affine = affine.copy()
            self.zooms = zooms
            self.view_generation += 1
            view_gen = self.view_generation
        return {
            "input_path": str(path),
            "working_input": str(working_p),
            "shape": [int(x) for x in data.shape[:3]],
            "zooms": [round(z, 3) for z in zooms],
            "modality": w_info["modality"],
            "intensity_units": w_info.get("intensity_units", "arbitrary"),
            "hu_verified": bool(w_info.get("hu_verified", False)),
            "wl_center": float(w_info["wl_center"]),
            "wl_width": float(w_info["wl_width"]),
            "wl_presets": w_info["presets"],
            "default_preset_id": w_info.get("default_preset_id"),
            "recommended_preset_id": meta.get("recommended_preset_id"),
            "source_kind": meta.get("source_kind"),
            "dicom_readonly": True,
            "view_gen": view_gen,
        }

    def load_mask(
        self,
        mask_path: Path,
        label_map: Optional[Dict[int, Dict[str, str]]] = None,
        expected_preview_token: Optional[int] = None,
    ) -> Dict[str, Any]:
        mp_res = Path(mask_path).resolve()
        ckey = None
        try:
            ckey = (str(mp_res), float(mp_res.stat().st_mtime))
        except OSError:
            ckey = None
        arr = self._mask_cache.get(ckey) if ckey else None
        if arr is None:
            nii = nib.as_closest_canonical(nib.load(str(mp_res)))
            arr = np.rint(nii.get_fdata()).astype(np.int32)
            if arr.ndim == 4:
                arr = arr[..., 0]
            if ckey is not None:
                if len(self._mask_cache) >= 8:
                    self._mask_cache.pop(next(iter(self._mask_cache)), None)
                self._mask_cache[ckey] = arr
        if label_map:
            lm = {int(k): v for k, v in label_map.items()}
        else:
            lm = self.label_map or {}
        uniq = [int(x) for x in np.unique(arr) if int(x) > 0]
        focus_voxel = None
        if uniq and arr.ndim == 3:
            fg = arr > 0
            z_counts = fg.sum(axis=(0, 1))
            z_max = int(z_counts.max()) if z_counts.size else 0
            if z_max > 0:
                max_zs = np.flatnonzero(z_counts == z_max)
                best_z = int(max_zs[len(max_zs) // 2])
                xs, ys = np.nonzero(fg[:, :, best_z])
                if xs.size > 0:
                    focus_voxel = [int(np.round(xs.mean())), int(np.round(ys.mean())), best_z]
        legend = []
        for lid in uniq:
            cidx = int(label_ids_to_lut_indices(np.array([lid]))[0])
            rgb = [int(c) for c in LABEL_LUT[cidx]]
            info = lm.get(lid) or {}
            legend.append(
                {
                    "label_id": lid,
                    "zh": info.get("zh") or f"结构_{lid}",
                    "en": info.get("en") or f"Structure_{lid}",
                    "color": f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}",
                }
            )
        with self.lock:
            if expected_preview_token is not None and expected_preview_token != self._preview_token:
                raise _StalePreviewError("已忽略过期的病例预览请求")
            self.mask = arr
            self.current_mask_path = Path(mask_path).resolve()
            self.label_map = lm
            self.view_generation += 1
            view_gen = self.view_generation
        return {
            "mask_path": str(mask_path),
            "labels_count": len(uniq),
            "legend": legend,
            "focus_voxel": focus_voxel,
            "view_gen": view_gen,
        }

    def load_case_preview_atomic(
        self,
        image_path: Path,
        mask_path: Optional[Path],
        label_map: Optional[Dict[int, Dict[str, str]]],
        expected_preview_token: int,
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        """Load image, optional mask, and stats off-lock, then commit ALL viewer state in ONE atomic lock block."""
        p_res = Path(image_path).resolve()
        ckey = None
        if p_res.is_file() and str(p_res).lower().endswith((".nii", ".nii.gz")):
            try:
                ckey = (str(p_res), float(p_res.stat().st_mtime))
            except OSError:
                ckey = None
        cached = self._vol_cache.get(ckey) if ckey else None
        if cached is not None:
            data, affine, zooms, meta = cached
            working_p = p_res
        else:
            if ckey is not None:
                working_p = p_res
                meta = {"modality": "CT" if "ct" in p_res.name.lower() else ("MR" if "mr" in p_res.name.lower() or "brats" in p_res.name.lower() else ("US" if "us" in p_res.name.lower() or "busi" in p_res.name.lower() else "CT")), "hu_verified": False, "wl_center": 40.0, "wl_width": 400.0, "source_kind": "nifti_direct"}
            else:
                conv_out = self.cache_root / f"_loaded_{uuid.uuid4().hex[:6]}.nii.gz"
                working_p, meta = load_or_convert_to_nifti(image_path, conv_out)
            nii = nib.as_closest_canonical(nib.load(str(working_p)))
            data = nii.get_fdata(dtype=np.float32)
            if data.ndim == 4:
                data = data[..., 0]
            zooms_r = nii.header.get_zooms()[:3]
            affine = nii.affine.copy()
            zooms = (float(zooms_r[0]), float(zooms_r[1]), float(zooms_r[2]))
            if ckey is not None:
                if len(self._vol_cache) >= 8:
                    self._vol_cache.pop(next(iter(self._vol_cache)), None)
                self._vol_cache[ckey] = (data, affine, zooms, meta)

        hu_flag: Optional[bool] = True if meta.get("hu_verified") else (detect_hu_ct(data) if meta.get("source_kind") == "nifti_direct" else None)
        w_info = compute_modality_windowing(data, meta.get("modality", "CT"), hu_verified=hu_flag)
        meta_out = dict(meta)
        meta_out["hu_verified"] = bool(w_info.get("hu_verified", False))
        meta_out["intensity_units"] = str(w_info.get("intensity_units", "arbitrary"))

        # Load optional mask + stats off-lock before acquiring self.lock
        m_arr = None
        lm: Dict[int, Dict[str, str]] = {}
        legend: List[Dict[str, Any]] = []
        uniq: List[int] = []
        focus_voxel = None
        rows: List[Dict[str, Any]] = []
        bio: Dict[str, Any] = {}
        mp_res: Optional[Path] = None
        if mask_path is not None and Path(mask_path).is_file():
            mp_res = Path(mask_path).resolve()
            mkey = None
            try:
                mkey = (str(mp_res), float(mp_res.stat().st_mtime))
            except OSError:
                mkey = None
            m_arr = self._mask_cache.get(mkey) if mkey else None
            if m_arr is None:
                mnii = nib.as_closest_canonical(nib.load(str(mp_res)))
                m_arr = np.rint(mnii.get_fdata()).astype(np.int32)
                if m_arr.ndim == 4:
                    m_arr = m_arr[..., 0]
                if mkey is not None:
                    if len(self._mask_cache) >= 8:
                        self._mask_cache.pop(next(iter(self._mask_cache)), None)
                    self._mask_cache[mkey] = m_arr
            lm = {int(k): v for k, v in (label_map or {}).items()}
            uniq = [int(x) for x in np.unique(m_arr) if int(x) > 0]
            if uniq and m_arr.ndim == 3:
                fg = m_arr > 0
                z_counts = fg.sum(axis=(0, 1))
                z_max = int(z_counts.max()) if z_counts.size else 0
                if z_max > 0:
                    max_zs = np.flatnonzero(z_counts == z_max)
                    best_z = int(max_zs[len(max_zs) // 2])
                    xs, ys = np.nonzero(fg[:, :, best_z])
                    if xs.size > 0:
                        focus_voxel = [int(np.round(xs.mean())), int(np.round(ys.mean())), best_z]
            for lid in uniq:
                cidx = int(label_ids_to_lut_indices(np.array([lid]))[0])
                rgb = [int(c) for c in LABEL_LUT[cidx]]
                info = lm.get(lid) or {}
                legend.append({
                    "label_id": lid,
                    "zh": info.get("zh") or f"结构_{lid}",
                    "en": info.get("en") or f"Structure_{lid}",
                    "color": f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}",
                })
            mod = w_info.get("modality", "CT")
            rows = compute_mask_statistics(working_p, mp_res, label_names=lm, modality=mod)
            bio = compute_clinical_biomarkers(rows, working_p, mp_res, modality=mod, hu_verified=bool(meta_out["hu_verified"]))

        # Single atomic commit: either ALL of image+mask+stats commit or NONE commit!
        with self.lock:
            if expected_preview_token != self._preview_token:
                raise _StalePreviewError("已忽略过期的病例预览请求")
            self.current_input_path = p_res
            self.current_working_nifti = working_p
            self.current_io_meta = meta_out
            self.volume = data
            self.affine = affine.copy()
            self.zooms = zooms
            self.current_sequences = []
            self.current_sequence_key = ""
            self.current_deid_mask_path = None
            self.current_context_nifti = None
            if m_arr is not None and mp_res is not None:
                self.mask = m_arr
                self.current_mask_path = mp_res
                self.label_map = lm
                self.stats_rows = rows
                self.biomarkers = bio
            else:
                self.mask = None
                self.current_mask_path = None
                self.label_map = {}
                self.stats_rows = []
                self.biomarkers = {}
            self.view_generation += 1
            view_gen = self.view_generation

        img_res = {
            "input_path": str(image_path),
            "working_input": str(working_p),
            "shape": [int(x) for x in data.shape[:3]],
            "zooms": [round(z, 3) for z in zooms],
            "modality": w_info["modality"],
            "intensity_units": w_info.get("intensity_units", "arbitrary"),
            "hu_verified": bool(w_info.get("hu_verified", False)),
            "wl_center": float(w_info["wl_center"]),
            "wl_width": float(w_info["wl_width"]),
            "wl_presets": w_info["presets"],
            "default_preset_id": w_info.get("default_preset_id"),
            "recommended_preset_id": meta.get("recommended_preset_id"),
            "source_kind": meta.get("source_kind"),
            "dicom_readonly": True,
            "view_gen": view_gen,
        }
        msk_info = (
            {
                "mask_path": str(mp_res),
                "labels_count": len(uniq),
                "legend": legend,
                "focus_voxel": focus_voxel,
                "view_gen": view_gen,
            }
            if m_arr is not None and mp_res is not None
            else None
        )
        return img_res, msk_info, rows, bio

    def clear_mask(self) -> int:
        with self.lock:
            self._preview_token += 1
            self.mask = None
            self.current_mask_path = None
            self.current_deid_mask_path = None
            self.current_context_nifti = None
            self.label_map = {}
            self.stats_rows = []
            self.biomarkers = {}
            self.view_generation += 1
            return self.view_generation

    def clear_viewer(self) -> Tuple[int, int]:
        """Completely clear displayed image, mask, demo sequences, and 3D scene state."""
        with self.lock:
            self._preview_token += 1
            self.current_input_path = None
            self.current_working_nifti = None
            self.current_mask_path = None
            self.current_deid_mask_path = None
            self.current_context_nifti = None
            self.current_io_meta = {}
            self.current_sequences = []
            self.current_sequence_key = ""
            self.volume = None
            self.mask = None
            self.affine = np.eye(4)
            self.zooms = (1.0, 1.0, 1.0)
            self.label_map = {}
            self.stats_rows = []
            self.biomarkers = {}
            self.last_output_dir = None
            self.last_excel_path = None
            self.last_html_path = None
            self.last_transparent_dir = None
            self.last_mesh_dir = None
            self.last_blender_script = None
            self.view_generation += 1
            return self.view_generation, self._preview_token

    def _canonical_in_root(self, candidate: Path, root: Path) -> bool:
        try:
            # Reject symlinks / Windows junctions on the target itself
            if candidate.is_symlink():
                return False
            c_real = os.path.realpath(str(candidate))
            r_real = os.path.realpath(str(root))
            return os.path.commonpath([r_real, c_real]) == r_real and c_real != r_real
        except Exception:
            return False

    def _session_path(self) -> Path:
        return self.cache_root / "last_session.json"

    def load_last_session(self) -> Dict[str, Any]:
        sp = self._session_path()
        if not sp.is_file():
            return {}
        try:
            raw = json.loads(sp.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return {}
            out = dict(raw)
            lbf = str(out.get("last_batch_folder") or "").strip()
            out["last_batch_folder_exists"] = bool(lbf and Path(lbf).is_dir())
            return out
        except Exception:
            return {}

    def save_last_session(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        allowed_keys = {
            "last_batch_folder",
            "scan_recursive",
            "output_dir",
            "selected_model_ids",
            "selected_sublabels",
            "label_mode",
            "naming_style",
            "merge_strategy",
            "clean_mode",
            "skip_existing",
            "auto_download",
            "deidentify",
            "live_preview_mode",
            "theme",
            "palette_id",
            "custom_label_colors",
            "bg_3d_color",
            "session_seq",
        }
        with self.lock:
            cur = self.load_last_session()
            cur.pop("last_batch_folder_exists", None)
            inc_seq = (updates or {}).get("session_seq")
            cur_seq = cur.get("session_seq")
            if isinstance(inc_seq, int) and isinstance(cur_seq, int) and inc_seq < cur_seq:
                res = dict(cur)
                lbf = str(res.get("last_batch_folder") or "").strip()
                res["last_batch_folder_exists"] = bool(lbf and Path(lbf).is_dir())
                return res
            for k, v in (updates or {}).items():
                if k in allowed_keys:
                    cur[k] = v
            sp = self._session_path()
            sp.parent.mkdir(parents=True, exist_ok=True)
            tmp = sp.with_name(f".{sp.name}.{uuid.uuid4().hex[:6]}.tmp")
            try:
                tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(str(tmp), str(sp))
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
            res = dict(cur)
            lbf = str(res.get("last_batch_folder") or "").strip()
            res["last_batch_folder_exists"] = bool(lbf and Path(lbf).is_dir())
            return res

    def _ledger_path(self) -> Path:
        return self.cache_root / "generated_labels_ledger.json"

    @staticmethod
    def _file_sha256(path: Path) -> str:
        import hashlib

        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(262144), b""):
                h.update(chunk)
        return h.hexdigest()

    def _read_ledger(self) -> List[Dict[str, Any]]:
        lp = self._ledger_path()
        if not lp.is_file():
            self._ledger_cache = []
            self._ledger_cache_mtime_ns = -1
            return []
        try:
            mtime_ns = lp.stat().st_mtime_ns
            if getattr(self, "_ledger_cache_mtime_ns", None) == mtime_ns and isinstance(getattr(self, "_ledger_cache", None), list):
                return list(self._ledger_cache)
            data = json.loads(lp.read_text(encoding="utf-8"))
            out = data if isinstance(data, list) else []
            self._ledger_cache = out
            self._ledger_cache_mtime_ns = mtime_ns
            return list(out)
        except Exception:
            return []

    def _read_ledger_index(self) -> Dict[str, Dict[str, Any]]:
        """O(1) lookup map `{realpath_lower: entry}` cached by ledger file mtime_ns."""
        lp = self._ledger_path()
        if not lp.is_file():
            self._ledger_index_cache = {}
            self._ledger_index_mtime_ns = -1
            return {}
        try:
            mtime_ns = lp.stat().st_mtime_ns
            if getattr(self, "_ledger_index_mtime_ns", None) == mtime_ns and isinstance(getattr(self, "_ledger_index_cache", None), dict):
                return self._ledger_index_cache
            entries = self._read_ledger()
            idx: Dict[str, Dict[str, Any]] = {}
            for item in entries:
                p = item.get("path")
                if p:
                    idx[os.path.realpath(str(p)).lower()] = item
            self._ledger_index_cache = idx
            self._ledger_index_mtime_ns = mtime_ns
            return idx
        except Exception:
            return {}

    def _write_ledger_atomic(self, items: List[Dict[str, Any]]) -> None:
        lp = self._ledger_path()
        lp.parent.mkdir(parents=True, exist_ok=True)
        tmp = lp.with_name(f".{lp.name}.{uuid.uuid4().hex[:6]}.tmp")
        try:
            tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(str(tmp), str(lp))
            self._ledger_cache = list(items)
            try:
                self._ledger_cache_mtime_ns = lp.stat().st_mtime_ns
            except Exception:
                self._ledger_cache_mtime_ns = -1
            self._ledger_index_mtime_ns = -1
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def record_generated_labels(self, records: List[Dict[str, Any]]) -> None:
        if not records:
            return
        with self.lock:
            existing = self._read_ledger()
            by_real: Dict[str, Dict[str, Any]] = {}
            for item in existing:
                p = item.get("path")
                if p:
                    by_real[os.path.realpath(str(p)).lower()] = item
            for rec in records:
                p = rec.get("path")
                if p and Path(str(p)).is_file():
                    rpath = os.path.realpath(str(p))
                    try:
                        digest = self._file_sha256(Path(rpath))
                    except Exception:
                        continue
                    by_real[rpath.lower()] = {
                        "path": rpath,
                        "sha256": digest,
                        "case_id": str(rec.get("case_id") or ""),
                        "task_tag": str(rec.get("task_tag") or ""),
                        "source_path": str(rec.get("source_path") or ""),
                        "organization": str(rec.get("organization") or "per_case"),
                        "naming_style": str(rec.get("naming_style") or "nnunet"),
                        "expected_class_count": int(rec.get("expected_class_count") or 1),
                    }
            items = list(by_real.values())[-20000:]
            try:
                self._write_ledger_atomic(items)
            except Exception:
                pass

    def prune_generated_ledger(self, deleted_paths: Set[str]) -> None:
        if not deleted_paths:
            return
        del_l = {os.path.realpath(p).lower() for p in deleted_paths}
        with self.lock:
            existing = self._read_ledger()
            kept = [item for item in existing if item.get("path") and os.path.realpath(str(item["path"])).lower() not in del_l]
            if len(kept) != len(existing):
                try:
                    self._write_ledger_atomic(kept)
                except Exception:
                    pass

    def _matches_ledger_fingerprint(self, item: Dict[str, Any], target_real: str) -> bool:
        expected_sha = str(item.get("sha256") or "")
        if not expected_sha:
            return False
        try:
            return self._file_sha256(Path(target_real)) == expected_sha
        except Exception:
            return False

    @staticmethod
    def _is_valid_nifti_header(path: Path) -> bool:
        """Fast O(1) NIfTI-1/2 header + gzip ISIZE integrity check (~0.04 ms/file)."""
        from batch_io import _is_valid_nifti_file

        return _is_valid_nifti_file(path)

    def is_clean_target_conflicting(
        self,
        target_path: Path,
        case_id: str,
        task_tag: str,
        source_path: str = "",
    ) -> bool:
        """
        Return True ONLY if `target_path` already exists on disk AND is recorded in the ledger
        as belonging to a DIFFERENT source image (different patient/input file).
        Never appends random task-hash suffixes (`_85264d`, `_merged_union_xxxx`) for the SAME
        source image so filenames stay 100% deterministic across runs!
        """
        if not target_path.is_file():
            return False
        cand_real = os.path.realpath(str(target_path)).lower()
        src_real = os.path.realpath(str(source_path)).lower() if source_path else ""
        if not src_real:
            return False
        with self.lock:
            idx = self._read_ledger_index()
        item = idx.get(cand_real)
        if item:
            rec_src = os.path.realpath(str(item["source_path"])).lower() if item.get("source_path") else ""
            if rec_src and rec_src != src_real:
                return True
        return False

    def has_clean_existing_label(
        self,
        out_dir: Path,
        case_id: str,
        task_tag: str,
        naming_style: str,
        source_path: str = "",
        organization: str = "per_case",
        existing_names: Optional[Set[str]] = None,
    ) -> bool:
        """
        Fast O(1) check whether a valid clean-mode label already exists in `out_dir` for `case_id`
        (supports BOTH previously generated SegTool labels AND pre-existing nnU-Net labels on disk).
        In `per_case` clean mode, ANY valid existing canonical label `<case>.nii.gz` belonging to
        the same source image (or pre-existing on disk) is immediately skipped regardless of model
        parameter/hash changes, preventing duplicate re-inference and filename drift!
        """
        from label_composer import _safe_case_id

        safe_cid = _safe_case_id(case_id)
        style = (naming_style or "nnunet").strip().lower()
        org = (organization or "per_case").strip().lower()
        if org in ("per_category", "separate"):
            org = "by_class"
        elif org in ("single_nifti", "merged"):
            org = "per_case"
        if org not in ("per_case", "by_class"):
            org = "per_case"
        pref = derive_default_label_filename(safe_cid, source_path=source_path, naming_style=style)
        out_root = Path(out_dir)
        if not out_root.exists():
            return False

        if org == "by_class":
            # In clean by_class mode, match organization, naming_style, case_id & source_path,
            # and verify EVERY recorded class mask under out_root is an intact valid NIfTI!
            with self.lock:
                entries = self._read_ledger()
            src_real = os.path.realpath(str(source_path)).lower() if source_path else ""
            expected_files: List[Path] = []
            required_cls_count = 0
            for item in entries:
                if str(item.get("case_id", "")).lower() != safe_cid.lower():
                    continue
                rec_org = str(item.get("organization") or "").strip().lower()
                if rec_org != "by_class":
                    continue
                rec_style = str(item.get("naming_style") or "").strip().lower()
                if rec_style and rec_style != style:
                    continue
                if task_tag and item.get("task_tag") and item.get("task_tag") != task_tag:
                    continue
                rec_src = os.path.realpath(str(item["source_path"])).lower() if item.get("source_path") else ""
                if src_real and rec_src and rec_src != src_real:
                    continue
                p_str = str(item.get("path") or "").strip()
                if not p_str:
                    continue
                cand_p = Path(p_str)
                # Ensure it lives in a class subfolder strictly inside out_root (not flat per_case!)
                if self._canonical_in_root(cand_p, out_root) and cand_p.parent.resolve() != out_root.resolve():
                    expected_files.append(cand_p)
                    required_cls_count = max(required_cls_count, int(item.get("expected_class_count") or 1))
            return (
                bool(expected_files)
                and len(expected_files) >= max(1, required_cls_count)
                and all(self._is_valid_nifti_header(fp) for fp in expected_files)
            )

        if existing_names is not None and pref.lower() not in existing_names:
            return False

        cand = out_root / pref
        if not self._is_valid_nifti_header(cand):
            return False
        # Only refuse skip if the ledger recorded this exact path for a DIFFERENT source image!
        cand_real = os.path.realpath(str(cand)).lower()
        src_real = os.path.realpath(str(source_path)).lower() if source_path else ""
        if src_real:
            with self.lock:
                idx = self._read_ledger_index()
            item = idx.get(cand_real)
            if item:
                rec_src = os.path.realpath(str(item["source_path"])).lower() if item.get("source_path") else ""
                if rec_src and rec_src != src_real:
                    return False
        return True

    def _has_generated_label_provenance(self, rp: Path) -> bool:
        """Strictly require explicit SegTool ownership in internal ledger (with SHA-256), .source_meta.json, label_index.json, or batch_label_manifest.json."""
        rp_real = os.path.realpath(str(rp))
        rp_real_l = rp_real.lower()
        # 0. Internal clean-mode provenance ledger (stored in cache/, verified by SHA-256 fingerprint!)
        with self.lock:
            ledger_entries = self._read_ledger()
        for item in ledger_entries:
            p = item.get("path")
            if p and os.path.realpath(str(p)).lower() == rp_real_l:
                if self._matches_ledger_fingerprint(item, rp_real):
                    return True
        # 1. Single-case .source_meta.json explicit owned mask list
        smeta = rp.parent / ".source_meta.json"
        if smeta.is_file() and not smeta.is_symlink():
            try:
                sd = json.loads(smeta.read_text(encoding="utf-8"))
                owned_s = [sd.get("primary_mask")] + list(sd.get("owned_masks") or [])
                if any(o and os.path.realpath(str(o)).lower() == rp_real_l for o in owned_s):
                    return True
            except Exception:
                pass
        # 2. Sibling label_index.json explicit owned paths
        idx_p = rp.parent / "label_index.json"
        if idx_p.is_file() and not idx_p.is_symlink():
            try:
                jd = json.loads(idx_p.read_text(encoding="utf-8"))
                owned = [jd.get("full_mask"), jd.get("nnunet_label")] + [c.get("path") for c in (jd.get("classes") or [])]
                if any(o and os.path.realpath(str(o)).lower() == rp_real_l for o in owned):
                    return True
            except Exception:
                pass
        # 3. Ancestor batch_label_manifest.json explicit owned paths (up to 4 levels)
        cur = rp.parent
        for _ in range(4):
            man_p = cur / "batch_label_manifest.json"
            if man_p.is_file() and not man_p.is_symlink():
                try:
                    md = json.loads(man_p.read_text(encoding="utf-8"))
                    for c in md.get("cases", []):
                        owned = [c.get("full_mask"), c.get("nnunet_label")] + [
                            bf.get("path") for bf in (c.get("by_class_files") or [])
                        ] + [cf.get("path") for cf in (c.get("classes") or [])]
                        if any(o and os.path.realpath(str(o)).lower() == rp_real_l for o in owned):
                            return True
                except Exception:
                    pass
                break
            if cur.parent == cur:
                break
            cur = cur.parent
        return False

    def is_deletable_output_path(self, target: Path, allow_index_json: bool = False) -> bool:
        """Strictly allow deleting SegTool-generated label artifacts inside outputs_root/last_output_dir."""
        try:
            if target.is_symlink():
                return False
            rp = Path(os.path.realpath(str(target)))
        except Exception:
            return False
        if not rp.is_file():
            return False
        lower_p = str(rp).lower()
        is_mask = lower_p.endswith((".nii.gz", ".nii", ".nrrd", ".mha", ".mhd"))
        is_idx = allow_index_json and rp.name.lower() == "label_index.json"
        if not (is_mask or is_idx):
            return False
        for protected in (self.current_input_path, self.current_working_nifti):
            if protected is not None:
                try:
                    if os.path.realpath(str(rp)).lower() == os.path.realpath(str(protected)).lower():
                        return False
                except Exception:
                    pass
        for forbidden_dir in (
            self.samples_root,
            self.frontend_dir,
            self.project_root / "assets",
            self.project_root / "weights",
            self.project_root / "registry",
            self.project_root / "subprojects",
            self.project_root / "backend",
            self.project_root / "app",
        ):
            if self._canonical_in_root(rp, forbidden_dir):
                return False
        allowed_roots = [self.outputs_root]
        if self.last_output_dir:
            allowed_roots.append(Path(self.last_output_dir))
        in_allowed = any(self._canonical_in_root(rp, root) for root in allowed_roots)
        if not in_allowed:
            return False
        return True if is_idx else self._has_generated_label_provenance(rp)

    def is_safe_serve_path(self, target: Path) -> bool:
        rp = target.resolve()
        for root in (self.outputs_root, self.cache_root, self.samples_root, self.frontend_dir):
            try:
                if os.path.commonpath([str(root), str(rp)]) == str(root):
                    return True
            except ValueError:
                continue
        return False


def _make_handler(state: HubState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return  # silence console noise

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                return

        def _send_bytes(self, data: bytes, ctype: str, status: int = 200, filename: Optional[str] = None, cache_ctrl: str = "no-store") -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", cache_ctrl)
                if filename:
                    self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.end_headers()
                self.wfile.write(data)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                return

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _check_request_security(self, is_post: bool = False) -> bool:
            """Guard loopback Host (DNS-rebinding) and Origin (cross-site POST) while allowing desktop & CLI clients."""
            bound_port = int(self.server.server_address[1])
            allowed_hosts = {f"127.0.0.1:{bound_port}", f"localhost:{bound_port}", "127.0.0.1", "localhost"}
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            if host_hdr and host_hdr not in allowed_hosts:
                self._send_json({"error": "Forbidden host"}, 403)
                return False
            if is_post:
                origin = (self.headers.get("Origin") or "").strip().lower()
                if origin and origin != "null":
                    parsed_o = urllib.parse.urlparse(origin)
                    o_host = (parsed_o.netloc or "").lower()
                    if parsed_o.scheme not in ("http", "https") or o_host not in allowed_hosts:
                        self._send_json({"error": "Forbidden cross-origin request"}, 403)
                        return False
            return True

        def do_GET(self) -> None:
            if not self._check_request_security(is_post=False):
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path == "/api/bootstrap":
                    from docker_runner import detect_docker_environment
                    from sync_shortcut import read_shortcut_info

                    now_ts = time.time()

                    def _cached_meta(key: str, fn, ttl: float = 60.0):
                        hit = state._meta_cache.get(key)
                        if hit and (now_ts - hit[0]) < ttl:
                            return hit[1]
                        val = fn()
                        state._meta_cache[key] = (now_ts, val)
                        return val

                    reg = state.weight_manager.load_registry()
                    demo_manifest_p = state.samples_root / "demo_manifest.json"
                    demo_info = json.loads(demo_manifest_p.read_text(encoding="utf-8")) if demo_manifest_p.exists() else None
                    hw = _cached_meta("hw", detect_host_hardware, 300.0)
                    docker = _cached_meta(
                        "docker",
                        lambda: _enrich_docker_status(state, detect_docker_environment(state.app_config)),
                        45.0,
                    )
                    shortcut = _cached_meta(
                        "shortcut",
                        lambda: read_shortcut_info(
                            shortcut_name=str((state.app_config.get("launcher") or {}).get("shortcut_name", "3D MedSeg Hub"))
                        ),
                        60.0,
                    )
                    self._send_json(
                        {
                            "config": state.app_config,
                            "hardware": hw,
                            "docker": docker,
                            "shortcut": shortcut,
                            "categories": reg.get("categories", []),
                            "presets": reg.get("clinical_presets", []),
                            "mirrors": reg.get("mirrors", []),
                            "models": state.get_models_enriched(),
                            "subprojects": state.weight_manager.load_subprojects(),
                            "cases": state.case_store.list_cases(),
                            "demo": demo_info,
                            "session": state.load_last_session(),
                            "preview_token": state.bump_preview_token(),
                            "job": state.job_status,
                            "viewer": {
                                "loaded": state.volume is not None,
                                "shape": [int(x) for x in state.volume.shape] if state.volume is not None else None,
                                "zooms": [round(z, 3) for z in state.zooms],
                                "has_mask": state.mask is not None,
                            },
                        }
                    )
                    return

                if path == "/api/slice":
                    plane = (qs.get("plane", ["axial"])[0]).lower()
                    if plane not in ("axial", "coronal", "sagittal"):
                        raise _BadRequestError(f"无效切面参数: {plane}")
                    idx = _parse_int_param(qs, "idx", 0)
                    wl = _parse_float_param(qs, "wl", 40.0)
                    ww = max(1e-6, _parse_float_param(qs, "ww", 400.0, strictly_positive=True))
                    alpha = _parse_float_param(qs, "alpha", 0.5, min_val=0.0, max_val=1.0)
                    mask_only = qs.get("mask_only", ["0"])[0] == "1"
                    vis_raw = qs.get("visible", [""])[0].strip()
                    vis_set: Optional[Set[int]] = None
                    if vis_raw == "none":
                        vis_set = set()
                    elif vis_raw:
                        vis_set = {int(x) for x in vis_raw.split(",") if x.strip().isdigit()}

                    with state.lock:
                        vol = state.volume
                        msk = state.mask
                        zooms = state.zooms
                        pal_id = state.active_palette
                        cust_cols = dict(state.custom_label_colors)
                    if vol is None and not (mask_only and msk is not None):
                        self._send_bytes(b"", "image/png", 204)
                        return

                    active_lut = build_palette_lut(pal_id, cust_cols, size=256)
                    ref_shape = msk.shape if (vol is None and msk is not None) else vol.shape
                    if plane == "axial":
                        idx = max(0, min(ref_shape[2] - 1, idx))
                        img_2d = np.rot90(vol[:, :, idx]) if vol is not None else None
                        m_2d = np.rot90(msk[:, :, idx]) if (msk is not None and msk.shape == ref_shape) else None
                    elif plane == "coronal":
                        idx = max(0, min(ref_shape[1] - 1, idx))
                        img_2d = np.rot90(vol[:, idx, :]) if vol is not None else None
                        m_2d = np.rot90(msk[:, idx, :]) if (msk is not None and msk.shape == ref_shape) else None
                    else:
                        idx = max(0, min(ref_shape[0] - 1, idx))
                        img_2d = np.rot90(vol[idx, :, :]) if vol is not None else None
                        m_2d = np.rot90(msk[idx, :, :]) if (msk is not None and msk.shape == ref_shape) else None

                    if mask_only:
                        if m_2d is None:
                            h, w = img_2d.shape if img_2d is not None else (64, 64)
                            rgba = np.zeros((h, w, 4), dtype=np.uint8)
                        else:
                            _, m_2d = resample_slice_arrays_physical(None, m_2d, plane, zooms, max_dim=768)
                            h, w = m_2d.shape
                            rgba = np.zeros((h, w, 4), dtype=np.uint8)
                            fg = (m_2d > 0) & np.isin(m_2d, list(vis_set)) if vis_set is not None else (m_2d > 0)
                            if np.any(fg):
                                rgba[fg, :3] = active_lut[np.clip(m_2d[fg], 1, 255)]
                                rgba[fg, 3] = int(max(40, min(255, alpha * 255)))
                        buf = io.BytesIO()
                        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
                        self._send_bytes(buf.getvalue(), "image/png")
                        return

                    low, high = wl - ww / 2.0, wl + ww / 2.0
                    clean_2d = np.nan_to_num(img_2d.astype(np.float32, copy=False), nan=low, posinf=high, neginf=low)
                    gray = (np.clip((clean_2d - low) / max(high - low, 1e-6), 0.0, 1.0) * 255.0).astype(np.uint8)
                    gray, m_2d = resample_slice_arrays_physical(gray, m_2d, plane, zooms, max_dim=768)
                    rgb = np.stack([gray, gray, gray], axis=-1)
                    if m_2d is not None and alpha > 0 and m_2d.shape == gray.shape:
                        if vis_set is not None:
                            fg = (m_2d > 0) & np.isin(m_2d, list(vis_set))
                        else:
                            fg = m_2d > 0
                        if np.any(fg):
                            cols = active_lut[np.clip(m_2d[fg], 1, 255)]
                            rgb[fg] = np.clip((1.0 - alpha) * rgb[fg].astype(np.float32) + alpha * cols.astype(np.float32), 0, 255).astype(np.uint8)
                    buf = io.BytesIO()
                    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
                    self._send_bytes(buf.getvalue(), "image/png")
                    return

                if path == "/api/3d-mesh":
                    preset = qs.get("preset", ["cinematic"])[0]
                    vis_raw = qs.get("visible", [""])[0].strip()
                    vis_set = None
                    if vis_raw == "none":
                        vis_set = set()
                    elif vis_raw:
                        vis_set = {int(x) for x in vis_raw.split(",") if x.strip().isdigit()}
                    with state.lock:
                        mpath, lm, ctx_p = state.current_mask_path, dict(state.label_map), state.current_context_nifti
                    if mpath is None or not state.vtk_renderer.is_available():
                        self._send_json({"ok": False, "error": "3D mesh unavailable"}, status=404)
                        return
                    try:
                        glb = state.vtk_renderer.export_glb_bytes(
                            mpath, lm, preset=preset, visible_labels=vis_set, context_nifti=ctx_p
                        )
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=500)
                        return
                    if not glb:
                        self._send_json({"ok": False, "error": "Empty 3D scene"}, status=404)
                        return
                    self._send_bytes(glb, "model/gltf-binary")
                    return

                if path == "/api/palettes":
                    with state.lock:
                        cur_pal = state.active_palette
                        cur_cust = dict(state.custom_label_colors)
                    self._send_json({
                        "ok": True,
                        "active_palette": cur_pal,
                        "custom_label_colors": cur_cust,
                        "palettes": list_palettes_payload(),
                    })
                    return

                if path == "/api/gallery/slots":
                    self._send_json({"ok": True, "slots": state.gallery.list_slots()})
                    return

                if path == "/api/gallery/mesh":
                    slot_id = str(qs.get("slot_id", [""])[0]).strip()
                    preset = str(qs.get("preset", ["cinematic"])[0]).strip() or "cinematic"
                    glb = state.gallery.get_mesh_glb(slot_id, preset=preset)
                    if not glb:
                        self._send_json({"ok": False, "error": "3D mesh unavailable"}, status=404)
                        return
                    self._send_bytes(glb, "model/gltf-binary")
                    return

                if path == "/api/gallery/slice":
                    slot_id = str(qs.get("slot_id", [""])[0]).strip()
                    plane = str(qs.get("plane", ["axial"])[0]).strip().lower()
                    if plane not in ("axial", "coronal", "sagittal"):
                        raise _BadRequestError(f"无效切面参数: {plane}")
                    idx = _parse_int_param(qs, "idx", 0)
                    wl_raw = qs.get("wl", [""])[0].strip()
                    ww_raw = qs.get("ww", [""])[0].strip()
                    wl_v = _parse_float_param(qs, "wl", 40.0) if wl_raw else None
                    ww_v = max(1e-6, _parse_float_param(qs, "ww", 400.0, strictly_positive=True)) if ww_raw else None
                    alpha = _parse_float_param(qs, "alpha", 0.55, min_val=0.0, max_val=1.0)
                    mask_only = qs.get("mask_only", ["0"])[0] == "1"
                    pal_q = str(qs.get("palette", [""])[0]).strip() or state.active_palette
                    col_q = normalize_hex_color(qs.get("color", [""])[0])
                    png = state.gallery.render_slice_png(
                        slot_id, plane=plane, idx=idx, wl=wl_v, ww=ww_v, alpha=alpha, mask_only=mask_only,
                        palette_id=pal_q, override_color=col_q,
                    )
                    if not png:
                        self._send_bytes(b"", "image/png", 204)
                        return
                    self._send_bytes(png, "image/png")
                    return

                if path == "/api/3d-preview":
                    az = _parse_float_param(qs, "az", 22.0)
                    el = _parse_float_param(qs, "el", 8.0, min_val=-90.0, max_val=90.0)
                    mode = qs.get("mode", ["surface"])[0]
                    preset = qs.get("preset", ["cinematic"])[0]
                    material = qs.get("material", ["pbr"])[0]
                    ambient = _parse_float_param(qs, "ambient", 0.12, min_val=0.0, max_val=2.0)
                    opacity_scale = _parse_float_param(qs, "opacity", 1.0, min_val=0.05, max_val=1.0)
                    is_drag = qs.get("drag", ["0"])[0] == "1"
                    engine_req = qs.get("engine", ["vtk"])[0]
                    vis_raw = qs.get("visible", [""])[0].strip()
                    vis_set = None
                    if vis_raw == "none":
                        vis_set = set()
                    elif vis_raw:
                        vis_set = {int(x) for x in vis_raw.split(",") if x.strip().isdigit()}
                    with state.lock:
                        vol, msk, mpath, lm, ctx_p = state.volume, state.mask, state.current_mask_path, dict(state.label_map), state.current_context_nifti
                        pal_id, cust_cols = state.active_palette, dict(state.custom_label_colors)
                    png = None
                    if mode == "mip":
                        png = _render_pbr_3d(msk, vol, azimuth_deg=az, elevation_deg=el, mode="mip", material=material, ambient=max(0.25, ambient), visible_labels=vis_set)
                    elif mpath is not None and state.vtk_renderer.is_available():
                        try:
                            png = state.vtk_renderer.render_png_bytes(
                                mpath,
                                lm,
                                azimuth_deg=az,
                                elevation_deg=el,
                                preset=preset,
                                material=material,
                                ambient=ambient,
                                visible_labels=vis_set,
                                size=680,
                                is_drag=is_drag,
                                context_nifti=ctx_p,
                                opacity_scale=opacity_scale,
                                palette_id=pal_id,
                                custom_colors=cust_cols,
                            )
                        except Exception:
                            png = None
                    if png is None:
                        # Never fall back to noisy voxel point clouds for clinical surface mode
                        buf = io.BytesIO()
                        Image.new("RGB", (680, 680), (8, 13, 21)).save(buf, format="PNG")
                        png = buf.getvalue()
                    self._send_bytes(png, "image/png")
                    return

                if path == "/api/voxel-info":
                    x = _parse_int_param(qs, "x", 0)
                    y = _parse_int_param(qs, "y", 0)
                    z = _parse_int_param(qs, "z", 0)
                    with state.lock:
                        vol, msk, aff, lm = state.volume, state.mask, state.affine, state.label_map
                    if vol is None:
                        self._send_json({"ok": False})
                        return
                    x = max(0, min(vol.shape[0] - 1, x))
                    y = max(0, min(vol.shape[1] - 1, y))
                    z = max(0, min(vol.shape[2] - 1, z))
                    mm = (aff[:3, :3] @ np.array([x, y, z], dtype=np.float64) + aff[:3, 3]).tolist()
                    lbl = int(msk[x, y, z]) if (msk is not None and msk.shape == vol.shape) else 0
                    linfo = lm.get(lbl) or {}
                    self._send_json(
                        {
                            "ok": True,
                            "voxel": [x, y, z],
                            "mm": [round(float(v), 1) for v in mm],
                            "value": round(float(vol[x, y, z]), 1),
                            "label_id": lbl,
                            "label_zh": linfo.get("zh") or (f"结构_{lbl}" if lbl > 0 else ""),
                            "label_en": linfo.get("en") or "",
                        }
                    )
                    return

                if path == "/api/segment/status":
                    self._send_json({"job": state.get_status_snapshot("job_status"), "download": state.get_status_snapshot("dl_status")})
                    return

                if path == "/api/batch/status":
                    self._send_json({"batch": state.get_status_snapshot("batch_status")})
                    return

                if path == "/api/models/download/status":
                    self._send_json({"download": state.get_status_snapshot("dl_status")})
                    return

                if path == "/api/models/download-all/status":
                    self._send_json({"download_all": state.get_status_snapshot("dl_all_status")})
                    return

                if path == "/api/app-update/status":
                    self._send_json({"ok": True, "update": state.app_updater.get_status()})
                    return

                if path == "/api/models":
                    self._send_json({"models": state.get_models_enriched()})
                    return

                if path == "/api/label-maps":
                    mid = str(qs.get("model", [""])[0]).strip()
                    if not mid:
                        self._send_json({"error": "missing model parameter"}, 400)
                        return
                    try:
                        entry = state.weight_manager.get_model_entry(mid)
                    except KeyError:
                        self._send_json({"error": f"unknown model: {mid}"}, 404)
                        return
                    self._send_json(state.label_registry.get_model_labels(entry))
                    return

                if path == "/api/label-catalog":
                    mod_q = str(qs.get("modality", ["ct"])[0]).strip().lower()
                    cat = state.label_registry.build_modality_catalog(state.get_models_enriched(), mod_q)
                    self._send_json({"ok": True, **cat})
                    return

                if path == "/api/demos":
                    mod_filter = str(qs.get("modality", [""])[0]).strip().lower()
                    demos = _list_public_demos(state.samples_root)
                    if mod_filter in ("ct", "mri", "mr", "us"):
                        norm_f = "mri" if mod_filter == "mr" else mod_filter
                        demos = [d for d in demos if d["modality"] == norm_f]
                    grouped = {"ct": [], "mri": [], "us": []}
                    for d in demos:
                        grouped.setdefault(d["modality"], []).append(d)
                    self._send_json({"ok": True, "total": len(demos), "demos": demos, "by_modality": grouped})
                    return

                if path == "/api/cases":
                    q = qs.get("q", [""])[0]
                    self._send_json({"cases": state.case_store.list_cases(search_query=q)})
                    return

                if path == "/api/docker/status":
                    from docker_runner import detect_docker_environment

                    self._send_json(_enrich_docker_status(state, detect_docker_environment(state.app_config)))
                    return

                if path == "/api/files":
                    fp_raw = qs.get("path", [""])[0]
                    if not fp_raw:
                        self._send_json({"error": "missing path"}, 400)
                        return
                    fp = Path(fp_raw).resolve()
                    if not fp.exists() or not fp.is_file() or not state.is_safe_serve_path(fp):
                        self._send_json({"error": "not allowed or missing"}, 404)
                        return
                    ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
                    self._send_bytes(fp.read_bytes(), ctype, filename=fp.name)
                    return

                # Static frontend files
                rel = path.lstrip("/") or "index.html"
                fp = (state.frontend_dir / rel).resolve()
                if fp.is_dir():
                    fp = fp / "index.html"
                if str(fp).startswith(str(state.frontend_dir.resolve())) and fp.is_file():
                    ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
                    if ctype == "application/javascript" or str(fp).endswith(".js"):
                        ctype = "application/javascript; charset=utf-8"
                    self._send_bytes(fp.read_bytes(), ctype, cache_ctrl="public, max-age=3600" if str(fp).lower().endswith((".png", ".jpg", ".jpeg", ".ico", ".svg", ".css", ".js")) else "no-store")
                    return

                self._send_json({"error": f"Not found: {path}"}, 404)
            except _BadRequestError as exc:
                self._send_json({"error": str(exc)}, 400)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)

        def do_POST(self) -> None:
            if not self._check_request_security(is_post=True):
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json()

                if path == "/api/load-image":
                    p = Path(str(body.get("path", "")).strip())
                    if not p.exists():
                        self._send_json({"error": f"路径不存在: {p}"}, 404)
                        return
                    info = inspect_input_path(p)
                    if info["kind"] == "dicom_dir" and len(info.get("series") or []) > 1 and not body.get("series_uid"):
                        self._send_json({"needs_series_choice": True, "series": info["series"], "path": str(p)})
                        return
                    res = state.load_image(p, series_uid=body.get("series_uid"))
                    self._send_json({"ok": True, **res})
                    return

                if path == "/api/load-demo":
                    kind = str(body.get("kind") or "ct").strip().lower()
                    req_demo_id = str(body.get("demo_id") or "").strip().lower()
                    all_demos = _list_public_demos(state.samples_root)
                    manifest_name = ""
                    if req_demo_id:
                        matched = next((d for d in all_demos if d["demo_id"].lower() == req_demo_id), None)
                        if matched:
                            manifest_name = matched["manifest_name"]
                            kind = matched["modality"]
                        else:
                            self._send_json({"error": f"未找到指定公开示例: {req_demo_id}"}, 404)
                            return
                    else:
                        if kind == "us" and not (state.samples_root / "demo_us_manifest.json").exists():
                            self._send_json({
                                "ok": True,
                                "kind": "us",
                                "label_only": True,
                                "notice": "超声 (US) 示例：本地未预置原始超声影像。已为你切换至超声模型分类，可导入公开 US DICOM/PNG/NIfTI 后一键生成脱敏透明掩膜。",
                                "preview_url": "/assets/public_samples/public_us_busi_fusion.png",
                            })
                            return
                        manifest_name = {
                            "mri": "demo_mri_manifest.json",
                            "mr": "demo_mri_manifest.json",
                            "us": "demo_us_manifest.json",
                        }.get(kind, "demo_manifest.json")
                    manifest_p = state.samples_root / manifest_name
                    if not manifest_p.exists():
                        self._send_json({"error": f"尚未生成 {kind.upper()} 演示案例 ({manifest_name})"}, 404)
                        return
                    demo = json.loads(manifest_p.read_text(encoding="utf-8"))
                    raw_mod = str(demo.get("modality") or kind).strip().lower()
                    norm_kind = "mri" if raw_mod.startswith("mr") else ("us" if raw_mod.startswith("us") else "ct")
                    deid_p = _resolve_demo_path(demo.get("deidentified_mask_path"), state.project_root) or Path("")
                    lm = {int(k): v for k, v in (demo.get("label_map") or {}).items()}
                    wk_p = _resolve_demo_path(demo.get("working_input"), state.project_root)
                    ov_p = _resolve_demo_path(demo.get("overlay_mask_path"), state.project_root)
                    has_raw_img = bool(wk_p and wk_p.exists())
                    is_brain_mri = norm_kind == "mri" and ("brats" in manifest_name.lower() or manifest_name == "demo_mri_manifest.json")
                    resolved_seqs = []
                    for s_item in (demo.get("sequences") or []):
                        s_copy = dict(s_item)
                        sp_res = _resolve_demo_path(s_copy.get("path"), state.project_root)
                        if sp_res is not None:
                            s_copy["path"] = str(sp_res)
                        resolved_seqs.append(s_copy)
                    if has_raw_img:
                        img_res = state.load_image(wk_p)
                        overlay_mask_p = ov_p if (ov_p and ov_p.exists()) else deid_p
                        msk_res = state.load_mask(overlay_mask_p, label_map=lm)
                        # Prefer full-res de-identified mask for crisp VTK 3D modeling if present
                        with state.lock:
                            state.current_mask_path = deid_p if deid_p.exists() else overlay_mask_p
                            state.current_context_nifti = wk_p if (is_brain_mri and wk_p and wk_p.exists()) else None
                            state.current_sequences = resolved_seqs
                            state.current_sequence_key = str(demo.get("default_sequence") or "")
                        mod_code = "MR" if norm_kind == "mri" else ("US" if norm_kind == "us" else "CT")
                        w_demo = compute_modality_windowing(state.volume, mod_code)
                        img_res["modality"] = mod_code
                        img_res["intensity_units"] = w_demo.get("intensity_units", "arbitrary")
                        img_res["hu_verified"] = bool(w_demo.get("hu_verified", False))
                        img_res["wl_center"] = float(w_demo["wl_center"])
                        img_res["wl_width"] = float(w_demo["wl_width"])
                        img_res["wl_presets"] = w_demo["presets"]
                        img_res["default_preset_id"] = w_demo.get("default_preset_id")
                        label_only_mode = False
                    else:
                        # Privacy-first label-only mode: NO raw CT/MRI pixels retained on disk!
                        msk_res = state.load_mask(deid_p, label_map=lm)
                        nii_m = nib.as_closest_canonical(nib.load(str(deid_p)))
                        zraw = nii_m.header.get_zooms()[:3]
                        with state.lock:
                            state.current_input_path = None
                            state.current_working_nifti = None
                            state.current_context_nifti = None
                            state.current_io_meta = {"modality": norm_kind.upper(), "hu_verified": False}
                            state.volume = np.zeros(state.mask.shape, dtype=np.float32)
                            state.affine = nii_m.affine.copy()
                            state.zooms = (float(zraw[0]), float(zraw[1]), float(zraw[2]))
                        img_res = {
                            "input_path": "",
                            "working_input": "",
                            "shape": [int(x) for x in state.mask.shape[:3]],
                            "zooms": [round(z, 3) for z in state.zooms],
                            "modality": f"{norm_kind.upper()} 脱敏标签",
                            "hu_verified": False,
                            "wl_center": 40.0,
                            "wl_width": 400.0,
                            "dicom_readonly": True,
                            "label_only": True,
                        }
                        label_only_mode = True
                    state.current_deid_mask_path = deid_p
                    state.stats_rows = demo.get("stats") or demo.get("statistics") or []
                    state.biomarkers = demo.get("biomarkers") or {}
                    _opt_res = lambda key: str(_resolve_demo_path(demo.get(key), state.project_root)) if demo.get(key) else None
                    state.last_output_dir = _opt_res("output_dir")
                    state.last_excel_path = _opt_res("excel_path")
                    state.last_html_path = _opt_res("html_report_path")
                    state.last_transparent_dir = _opt_res("transparent_dir")
                    state.last_mesh_dir = _opt_res("mesh_dir")
                    state.last_blender_script = _opt_res("blender_script")
                    dflt_meta = _DEMO_DEFAULTS.get(manifest_name, {})
                    self._send_json(
                        {
                            "ok": True,
                            "kind": norm_kind,
                            "demo_id": demo.get("demo_id") or dflt_meta.get("demo_id") or norm_kind,
                            "demo_title": demo.get("title") or dflt_meta.get("title") or norm_kind.upper(),
                            "label_only": label_only_mode,
                            "image": img_res,
                            "mask": msk_res,
                            "sequences": resolved_seqs,
                            "active_sequence": str(demo.get("default_sequence") or ""),
                            "stats": state.stats_rows,
                            "biomarkers": state.biomarkers,
                            "outputs": {
                                "output_dir": state.last_output_dir,
                                "excel_path": state.last_excel_path,
                                "html_report_path": state.last_html_path,
                                "deidentified_mask_path": str(deid_p),
                                "transparent_dir": state.last_transparent_dir,
                                "mesh_dir": state.last_mesh_dir,
                                "blender_script": state.last_blender_script,
                                "source_sha256_verified": demo.get("source_sha256_verified", False),
                                "phi_clean": demo.get("phi_clean", False),
                            },
                            "demo": demo,
                        }
                    )
                    return

                if path == "/api/demo/switch-sequence":
                    seq_key = str(body.get("sequence") or "").strip().lower()
                    seqs = list(state.current_sequences or [])
                    match = next((s for s in seqs if str(s.get("key") or "").lower() == seq_key), None)
                    if not match:
                        self._send_json({"error": f"当前病例不含序列: {seq_key}"}, 404)
                        return
                    seq_p = _resolve_demo_path(match.get("path"), state.project_root) or Path("")
                    if not seq_p.exists():
                        self._send_json({"error": f"序列文件不存在: {seq_p}"}, 404)
                        return
                    img_res = state.load_image(seq_p, keep_mask=True)
                    w_s = compute_modality_windowing(state.volume, "MR")
                    img_res["modality"] = "MR"
                    img_res["wl_center"] = float(w_s["wl_center"])
                    img_res["wl_width"] = float(w_s["wl_width"])
                    img_res["wl_presets"] = w_s["presets"]
                    with state.lock:
                        state.current_sequence_key = seq_key
                    self._send_json({"ok": True, "sequence": seq_key, "label": match.get("label", seq_key), "image": img_res})
                    return

                if path == "/api/segment/start":
                    with state.lock:
                        if state.upgrade_in_progress:
                            self._send_json({"error": "正在执行软件升级，请等待升级完成后再启动分割"}, 409)
                            return
                        if state.job_status.get("state") == "running":
                            self._send_json({"error": "已有分割任务在运行"}, 409)
                            return
                        if state.current_working_nifti is None:
                            self._send_json({"error": "请先选择或拖入影像文件"}, 400)
                            return
                    engine_id = str(body.get("engine") or "totalsegmentator")
                    task = str(body.get("task") or "total")
                    params = dict(body.get("params") or {})
                    deidentify = bool(body.get("privacy_deidentify", True))
                    clean_mode = bool(body.get("clean_mode", True))
                    export_meshes_flag = False if clean_mode else bool(body.get("export_meshes", False))
                    auto_download = bool(body.get("auto_download", True))
                    label_output_mode = str(body.get("label_output_mode") or "single_nifti").lower()
                    if label_output_mode not in ("per_category", "single_nifti", "separate", "merged", "both"):
                        label_output_mode = "single_nifti"
                    existing_policy = str(body.get("existing_policy") or "skip").lower()
                    if existing_policy not in ("skip", "overwrite"):
                        existing_policy = "skip"
                    custom_out_raw = str(body.get("output_dir") or "").strip()
                    naming_style = str(body.get("naming_style") or "nnunet").lower()
                    merge_strategy = str(body.get("merge_strategy") or "union").strip().lower()
                    if merge_strategy not in ("distinct", "union", "vote"):
                        merge_strategy = "union"
                    model_queue = body.get("models")
                    if not isinstance(model_queue, list) or not model_queue:
                        model_queue = [{"id": f"{engine_id}_{task}", "engine": engine_id, "task": task, "params": params}]
                    for mq_chk in model_queue:
                        if is_forbidden_model(mq_chk):
                            self._send_json({"error": f"模型 {mq_chk.get('id')} 属于已排除的未公开数据集，禁止运行"}, 403)
                            return

                    def _bg_seg() -> None:
                        t0 = time.time()
                        try:
                            import hashlib

                            state.job_status = {"state": "running", "progress": 5, "message": f"正在初始化 {len(model_queue)} 个分割任务..."}
                            working_in = state.current_working_nifti
                            src_resolved = str(Path(str(state.current_input_path or working_in)).resolve())
                            case_id = derive_nnunet_case_id(state.current_input_path or working_in)
                            base_out = Path(custom_out_raw).resolve() if custom_out_raw else state.outputs_root
                            base_out.mkdir(parents=True, exist_ok=True)
                            clean_tmp_dir: Optional[Path] = None
                            if clean_mode:
                                # Clean mode: run all intermediate work in cache/, write ONLY final label .nii.gz in base_out!
                                clean_tmp_dir = state.cache_root / f"_clean_seg_{uuid.uuid4().hex[:8]}"
                                clean_tmp_dir.mkdir(parents=True, exist_ok=True)
                                job_dir = clean_tmp_dir
                            else:
                                job_dir = base_out / case_id
                                # Prevent silent overwrite when two distinct source folders share the same case_id
                                idx_suffix = 2
                                while (job_dir / ".source_meta.json").is_file():
                                    try:
                                        prev_src = str(json.loads((job_dir / ".source_meta.json").read_text(encoding="utf-8")).get("source_path") or "")
                                        if prev_src.lower() == src_resolved.lower():
                                            break
                                    except Exception:
                                        break
                                    job_dir = base_out / f"{case_id}__{idx_suffix}"
                                    idx_suffix += 1
                                job_dir.mkdir(parents=True, exist_ok=True)
                                try:
                                    (job_dir / ".source_meta.json").write_text(
                                        json.dumps({"case_id": case_id, "source_path": src_resolved}, ensure_ascii=False, indent=2),
                                        encoding="utf-8",
                                    )
                                except Exception:
                                    pass
                            mod = state.current_io_meta.get("modality", "CT")

                            task_outputs: List[Dict[str, Any]] = []
                            all_rows: List[Dict[str, Any]] = []
                            exec_labels: List[str] = []
                            n_q = len(model_queue)
                            is_multi_merged_clean = bool(
                                clean_mode and n_q > 1 and label_output_mode in ("single_nifti", "merged")
                            )
                            resolved_m_tags: List[str] = []
                            for mq_t in model_queue:
                                _eng_t = str(mq_t.get("engine") or engine_id)
                                _tsk_t = str(mq_t.get("task") or task)
                                _roi_raw = mq_t.get("roi_subset") or (mq_t.get("params") or {}).get("roi_subset") or []
                                _roi = [str(x).strip() for x in _roi_raw if str(x).strip()] if isinstance(_roi_raw, list) else []
                                _btag = str(mq_t.get("id") or f"{_eng_t}_{_tsk_t}")
                                _sh = hashlib.sha1(",".join(sorted(_roi)).encode("utf-8")).hexdigest()[:6] if _roi else ""
                                resolved_m_tags.append(f"{_btag}_roi_{_sh}" if _sh else _btag)
                            merged_clean_tag = (
                                f"merged_{merge_strategy}_" + hashlib.sha1("+".join(resolved_m_tags).encode("utf-8")).hexdigest()[:8]
                                if n_q > 1
                                else resolved_m_tags[0]
                            )

                            for q_idx, mq in enumerate(model_queue):
                                m_eng_id = str(mq.get("engine") or engine_id)
                                m_task = str(mq.get("task") or task)
                                m_params = dict(mq.get("params") or {})
                                roi_sub_raw = mq.get("roi_subset") or m_params.get("roi_subset") or []
                                roi_subset = [str(x).strip() for x in roi_sub_raw if str(x).strip()] if isinstance(roi_sub_raw, list) else []
                                if roi_subset:
                                    m_params["roi_subset"] = roi_subset
                                else:
                                    m_params.pop("roi_subset", None)
                                base_tag = str(mq.get("id") or f"{m_eng_id}_{m_task}")
                                m_tag = resolved_m_tags[q_idx]
                                eng = state.engines[m_eng_id]
                                sub_dir = job_dir / f"task_{m_tag}"
                                sub_dir.mkdir(parents=True, exist_ok=True)
                                if clean_mode:
                                    clean_target_name = derive_default_label_filename(case_id, source_path=src_resolved, naming_style=naming_style)
                                    reuse_candidate = base_out / clean_target_name
                                    can_reuse_clean = state.has_clean_existing_label(
                                        base_out, case_id, merged_clean_tag if is_multi_merged_clean else m_tag, naming_style, src_resolved
                                    )
                                    if existing_policy == "skip" and is_multi_merged_clean and can_reuse_clean and reuse_candidate.exists():
                                        state.job_status.update({"progress": 84, "message": f"检测到已有标签 {clean_target_name}，已秒级跳过并直接复用！"})
                                        # Inspect actual voxel IDs in reuse_candidate so reused label metadata matches disk contents
                                        try:
                                            _r_arr = np.rint(np.asarray(nib.load(str(reuse_candidate)).dataobj)).astype(np.int32)
                                            _present_ids = [int(v) for v in np.unique(_r_arr) if int(v) > 0]
                                        except Exception:
                                            _present_ids = [1]
                                        lm_merged: Dict[int, Dict[str, str]] = {}
                                        if merge_strategy in ("union", "vote") and _present_ids == [1]:
                                            tag_names = [str(mq_x.get("id") or mq_x.get("task") or "model") for mq_x in model_queue]
                                            first_lm = {int(k): v for k, v in (eng.get_label_map(m_task) or {}).items()}
                                            first_lbl = next(iter(first_lm.values()), {}) if first_lm else {}
                                            zh_base = str(first_lbl.get("zh") or first_lbl.get("en") or "联合融合病灶")
                                            mode_lbl = "并集" if merge_strategy == "union" else "共识"
                                            lm_merged[1] = {
                                                "key": str(first_lbl.get("key") or "merged_lesion"),
                                                "en": f"{first_lbl.get('en') or 'Merged Lesion'} ({mode_lbl})",
                                                "zh": f"{zh_base}（{mode_lbl} · {len(tag_names)}模型）",
                                            }
                                        else:
                                            next_gid = 1
                                            for mq_x in model_queue:
                                                eng_x = state.engines.get(str(mq_x.get("engine") or engine_id))
                                                tsk_x = str(mq_x.get("task") or task)
                                                lm_x = {int(k): v for k, v in ((eng_x.get_label_map(tsk_x) if eng_x else {}) or {}).items()}
                                                for _lid_x, meta_x in sorted(lm_x.items()):
                                                    lm_merged[next_gid] = dict(meta_x) if isinstance(meta_x, dict) else {"key": f"label_{next_gid}", "en": str(meta_x), "zh": str(meta_x)}
                                                    next_gid += 1
                                            for pid in _present_ids:
                                                if pid not in lm_merged:
                                                    lm_merged[pid] = {"key": f"structure_{pid}", "en": f"Structure {pid}", "zh": f"已有结构 #{pid}"}
                                        exec_labels.append("reused_existing")
                                        rows_i = compute_mask_statistics(working_in, reuse_candidate, label_names=lm_merged, modality=mod)
                                        all_rows.extend(rows_i)
                                        task_outputs.append({"task_tag": merged_clean_tag, "mask_path": reuse_candidate, "label_map": lm_merged})
                                        break
                                else:
                                    pref_single_name = derive_default_label_filename(case_id, source_path=src_resolved, naming_style=naming_style)
                                    existing_candidates = [
                                        job_dir / "separate_labels" / m_tag / pref_single_name,
                                        job_dir / "separate_labels" / m_tag / f"{case_id}.nii.gz",
                                        job_dir / "separate_labels" / m_tag / f"{case_id}_label.nii.gz",
                                        job_dir / "separate_labels" / m_tag / f"{case_id}_trans.nii.gz",
                                        job_dir / "separate_labels" / m_tag / f"{case_id}_mask.nii.gz",
                                        job_dir / "separate_labels" / m_tag / "mask_deidentified.nii.gz",
                                    ]
                                    reuse_candidate = next((p for p in existing_candidates if p.exists()), existing_candidates[0])
                                    can_reuse_clean = True
                                pct_base = int(8 + 74 * q_idx / n_q)
                                pct_span = max(10, int(74 / n_q))

                                if existing_policy == "skip" and can_reuse_clean and reuse_candidate.exists() and reuse_candidate.stat().st_size >= 32:
                                    state.job_status.update({"progress": min(84, pct_base + pct_span), "message": f"[{m_tag}] 检测到已有分割，已跳过并直接复用！"})
                                    pmask_i = reuse_candidate
                                    lm_i = {int(k): v for k, v in (eng.get_label_map(m_task) or {}).items()}
                                    if roi_subset:
                                        keep_ids = _resolve_roi_label_ids(lm_i, roi_subset)
                                        if keep_ids:
                                            lm_i = {k: v for k, v in lm_i.items() if k in keep_ids}
                                    exec_labels.append("reused_existing")
                                    rows_i = compute_mask_statistics(working_in, pmask_i, label_names=lm_i, modality=mod)
                                    for r_item in rows_i:
                                        r_item["source_task"] = m_tag
                                    all_rows.extend(rows_i)
                                    task_outputs.append({"task_tag": m_tag, "mask_path": pmask_i, "label_map": lm_i})
                                    continue

                                def _pcb(p: int, msg: str, _b: int = pct_base, _s: int = pct_span, _tag: str = m_tag) -> None:
                                    state.job_status.update({"progress": min(84, _b + int(_s * p / 100.0)), "message": f"[{_tag}] {msg}"})

                                # Just-in-time auto-download if user checked a task whose weights aren't installed locally yet
                                if auto_download:
                                    try:
                                        m_entry = state.weight_manager.get_model_entry(base_tag)
                                        if not eng.check_model_installed(m_entry) and (
                                            m_entry.get("download_mode") == "totalseg_builtin"
                                            or m_entry.get("download_url")
                                            or m_entry.get("hf_bundle_repo")
                                            or m_entry.get("hf_nnunet_repo")
                                        ):
                                            state.job_status.update({"message": f"[{base_tag}] 本地缺少权重，正在自动下载并配置..."})
                                            state.weight_manager.download_model(base_tag, progress_cb=lambda p, msg, _tag=base_tag: state.job_status.update({"message": f"[{_tag} 自动下载] {msg}"}))
                                    except KeyError:
                                        pass

                                # CT Hounsfield Unit (HU) sanity guard: prevent silent garbage inference on [0,1] pre-normalized inputs
                                if (
                                    m_eng_id == "totalsegmentator"
                                    and str(mod).upper() == "CT"
                                    and "mr" not in m_task.lower().split("_")
                                    and not m_task.lower().endswith("_mr")
                                ):
                                    try:
                                        _chk_nii = nib.load(str(working_in))
                                        _chk_arr = np.asarray(_chk_nii.dataobj, dtype=np.float32)
                                        _vmin = float(np.nanmin(_chk_arr))
                                        _vmax = float(np.nanmax(_chk_arr))
                                        if _vmin > -200.0 and _vmax < 200.0:
                                            raise ValueError(
                                                f"输入 CT 影像强度范围异常（min={_vmin:.2f}, max={_vmax:.2f}），疑似已归一化 [0,1] 数据而非原始 Hounsfield 单位（HU）。"
                                                "TotalSegmentator CT 模型要求原始 HU 影像（空气约 -1000 HU）；请更换原始 CT DICOM/NIfTI 或选用匹配该数据集的专用 nnU-Net 模型。"
                                            )
                                    except ValueError:
                                        raise
                                    except Exception:
                                        pass

                                res, exec_label = execute_engine_job(
                                    project_root=state.project_root,
                                    app_config=state.app_config,
                                    engine_id=m_eng_id,
                                    payload={
                                        "action": "infer",
                                        "engine": m_eng_id,
                                        "weights_dir": str(eng.weights_dir),
                                        "source_dir": str(eng.source_dir) if eng.source_dir else None,
                                        "input_path": str(working_in),
                                        "output_dir": str(sub_dir),
                                        "task": m_task,
                                        "params": m_params,
                                    },
                                    progress_cb=_pcb,
                                    on_runner_created=lambda r: setattr(state, "active_runner", r),
                                )
                                exec_labels.append(exec_label)
                                pmask_i = Path(res["primary_mask_path"])
                                lm_i = {int(k): v for k, v in (res.get("label_map") or {}).items()}
                                if roi_subset:
                                    keep_ids = _resolve_roi_label_ids(lm_i, roi_subset)
                                    if keep_ids:
                                        filtered_p = sub_dir / "segmentation_roi_filtered.nii.gz"
                                        pmask_i = _filter_mask_file_by_roi(pmask_i, filtered_p, keep_ids)
                                        lm_i = {k: v for k, v in lm_i.items() if k in keep_ids}
                                # Compute unclipped per-task statistics BEFORE any overlay merging!
                                rows_i = compute_mask_statistics(working_in, pmask_i, label_names=lm_i, sub_masks=None if roi_subset else res.get("sub_masks"), modality=mod)
                                for r_item in rows_i:
                                    r_item["source_task"] = m_tag
                                all_rows.extend(rows_i)
                                task_outputs.append({"task_tag": m_tag, "mask_path": pmask_i, "label_map": lm_i})

                            state.job_status.update({"progress": 86, "message": f"正在按模式「{label_output_mode}」保存脱敏标签并检测重叠..."})
                            explicit_sub_req = any(bool(mq.get("roi_subset")) for mq in model_queue)
                            composed = compose_multi_task_outputs(
                                task_outputs, job_dir, mode=label_output_mode, deidentify=deidentify,
                                naming_style=naming_style, case_prefix=case_id,
                                group_families=not explicit_sub_req,
                                source_path=src_resolved,
                                merge_strategy=merge_strategy,
                            )

                            if composed.get("merged_mask_path"):
                                use_mask = Path(composed["merged_mask_path"])
                                lm = {int(k): v for k, v in (composed.get("merged_label_map") or {}).items()}
                            else:
                                # Separate-only mode: display first task's unclipped de-identified mask
                                first_sep = composed["separate_tasks"][0]
                                use_mask = Path(first_sep["full_mask"])
                                lm = task_outputs[0]["label_map"]

                            deid_info = None
                            trans_info = None
                            xlsx = None
                            html_p = None
                            mesh_manifest = None

                            if clean_mode:
                                # Clean mode: write ONLY pure .nii.gz label file(s) into base_out, ZERO extra reports/PNGs/JSONs!
                                clean_records: List[Dict[str, Any]] = []
                                if label_output_mode in ("per_category", "separate"):
                                    cat_out_dir = base_out / case_id
                                    cat_out_dir.mkdir(parents=True, exist_ok=True)
                                    for sep_t in composed.get("separate_tasks") or []:
                                        for cls_i in sep_t.get("classes") or []:
                                            src_cf = Path(cls_i["path"])
                                            if src_cf.is_file():
                                                dst_cf = cat_out_dir / src_cf.name
                                                shutil.copy2(str(src_cf), str(dst_cf))
                                                clean_records.append({
                                                    "path": str(dst_cf.resolve()),
                                                    "case_id": case_id,
                                                    "task_tag": sep_t.get("task_tag", ""),
                                                    "source_path": src_resolved,
                                                })
                                    primary_name = derive_default_label_filename(case_id, source_path=src_resolved, naming_style=naming_style)
                                    final_mask_p = cat_out_dir / primary_name
                                    final_out_dir = cat_out_dir
                                else:
                                    primary_name = derive_default_label_filename(case_id, source_path=src_resolved, naming_style=naming_style)
                                    final_mask_p = base_out / primary_name
                                    final_out_dir = base_out
                                if deidentify:
                                    deid_info = save_deidentified_nifti_mask(use_mask, final_mask_p)
                                else:
                                    shutil.copy2(str(use_mask), str(final_mask_p))
                                clean_records.append({
                                    "path": str(final_mask_p.resolve()),
                                    "case_id": case_id,
                                    "task_tag": merged_clean_tag if is_multi_merged_clean else ",".join(t["task_tag"] for t in task_outputs),
                                    "source_path": src_resolved,
                                    "organization": "by_class" if label_output_mode in ("per_category", "separate") else "per_case",
                                    "naming_style": naming_style,
                                    "expected_class_count": 1,
                                })
                                state.record_generated_labels(clean_records)
                                use_mask = final_mask_p
                                rows = all_rows
                                bio = compute_clinical_biomarkers(rows, working_in, use_mask, modality=mod, hu_verified=bool(state.current_io_meta.get("hu_verified", False)))
                                msk_info = state.load_mask(use_mask, label_map=lm)
                                state.current_deid_mask_path = use_mask if deidentify else None
                                state.stats_rows = rows
                                state.biomarkers = bio
                                state.last_output_dir = str(final_out_dir)
                                state.last_excel_path = None
                                state.last_html_path = None
                                state.last_transparent_dir = None
                                state.last_mesh_dir = None
                                state.last_blender_script = None
                                out_dir_for_record = str(final_out_dir)
                            else:
                                if deidentify:
                                    primary_deid_name = derive_default_label_filename(case_id, source_path=src_resolved, naming_style=naming_style)
                                    deid_p = job_dir / primary_deid_name
                                    deid_info = save_deidentified_nifti_mask(use_mask, deid_p)
                                    use_mask = deid_p
                                    trans_info = export_transparent_overlay_pngs(deid_p, job_dir / "transparent_overlays")
                                # Persist explicit generated-mask ownership in .source_meta.json
                                try:
                                    owned_single = [str(Path(use_mask).resolve())]
                                    if composed.get("merged_mask_path"):
                                        owned_single.append(str(Path(composed["merged_mask_path"]).resolve()))
                                    (job_dir / ".source_meta.json").write_text(
                                        json.dumps(
                                            {
                                                "case_id": case_id,
                                                "source_path": src_resolved,
                                                "primary_mask": str(Path(use_mask).resolve()),
                                                "owned_masks": list(dict.fromkeys(owned_single)),
                                            },
                                            ensure_ascii=False,
                                            indent=2,
                                        ),
                                        encoding="utf-8",
                                    )
                                except Exception:
                                    pass

                                state.job_status.update({"progress": 92, "message": "正在汇总多模型无遮挡定量指标与报表..."})
                                rows = all_rows
                                exec_label = ", ".join(dict.fromkeys(exec_labels))
                                bio = compute_clinical_biomarkers(rows, working_in, use_mask, modality=mod, hu_verified=bool(state.current_io_meta.get("hu_verified", False)))
                                meta = {
                                    "应用名称": state.app_config.get("app_name"),
                                    "执行环境": exec_label,
                                    "分割队列": ", ".join(t["task_tag"] for t in task_outputs),
                                    "标签输出模式": label_output_mode,
                                    "跨任务重叠项": len(composed.get("overlaps") or []),
                                    "脱敏模式": "已启用（匿名头信息）" if deidentify else "未启用",
                                    "clinical_disclaimer": state.app_config.get("clinical_disclaimer", ""),
                                }
                                xlsx = export_statistics_to_excel(rows, job_dir / "segmentation_statistics.xlsx", meta=meta, biomarkers=bio)
                                export_statistics_to_csv(rows, job_dir / "segmentation_statistics.csv")
                                export_statistics_to_json(rows, job_dir / "segmentation_statistics.json", biomarkers=bio, meta=meta)
                                html_p = generate_html_report(job_dir / "clinical_report.html", working_in, use_mask, rows, bio, meta)

                                if export_meshes_flag:
                                    state.job_status.update({"progress": 95, "message": "正在导出 STL/OBJ 网格与 Blender 渲染脚本..."})
                                    mesh_manifest = export_mask_to_meshes(use_mask, job_dir, label_map=lm)

                                if state.vtk_renderer.is_available():
                                    state.job_status.update({"progress": 98, "message": "正在自动执行离线三维 PBR 标签渲染..."})
                                    try:
                                        with state.lock:
                                            pal_snap = state.active_palette
                                            cust_snap = dict(state.custom_label_colors)
                                        state.vtk_renderer.export_offline_renders(
                                            use_mask,
                                            lm,
                                            job_dir / "renders_3d",
                                            size=1024,
                                            preset="cinematic",
                                            palette_id=pal_snap,
                                            custom_colors=cust_snap,
                                        )
                                    except Exception:
                                        pass

                                msk_info = state.load_mask(use_mask, label_map=lm)
                                state.current_deid_mask_path = use_mask if deidentify else None
                                state.stats_rows = rows
                                state.biomarkers = bio
                                state.last_output_dir = str(job_dir)
                                state.last_excel_path = str(xlsx)
                                state.last_html_path = str(html_p)
                                state.last_transparent_dir = trans_info["out_dir"] if trans_info else None
                                state.last_mesh_dir = mesh_manifest["mesh_dir"] if mesh_manifest else None
                                state.last_blender_script = mesh_manifest.get("blender_script") if mesh_manifest else None
                                out_dir_for_record = str(job_dir)

                            cid = state.case_store.add_case(
                                {
                                    "modality": mod,
                                    "input_path": str(state.current_input_path),
                                    "input_name": case_id,
                                    "engine": engine_id,
                                    "task": task,
                                    "status": "completed",
                                    "elapsed_sec": round(time.time() - t0, 2),
                                    "num_structures": len(rows),
                                    "output_dir": out_dir_for_record,
                                    "working_input": str(working_in),
                                    "primary_mask_path": str(use_mask),
                                    "excel_path": str(xlsx) if xlsx else "",
                                    "html_report_path": str(html_p) if html_p else "",
                                    "mesh_dir": state.last_mesh_dir or "",
                                    "summary": bio,
                                }
                            )
                            state.job_status = {
                                "state": "completed",
                                "progress": 100,
                                "message": (
                                    f"干净模式完成！仅输出标签 {Path(use_mask).name}（{len(rows)} 个结构，耗时 {round(time.time() - t0, 1)}s）"
                                    if clean_mode
                                    else f"完成！共分割 {len(rows)} 个结构，耗时 {round(time.time() - t0, 1)}s"
                                ),
                                "case_id": cid,
                                "mask": msk_info,
                                "stats": rows,
                                "biomarkers": bio,
                                "outputs": {
                                    "output_dir": state.last_output_dir,
                                    "excel_path": state.last_excel_path,
                                    "html_report_path": state.last_html_path,
                                    "deidentified_mask_path": str(use_mask) if deidentify else None,
                                    "transparent_dir": state.last_transparent_dir,
                                    "mesh_dir": state.last_mesh_dir,
                                    "blender_script": state.last_blender_script,
                                },
                                "deid_info": deid_info,
                            }
                        except Exception as exc:
                            state.job_status = {"state": "failed", "progress": 0, "message": str(exc)}
                        finally:
                            state.active_runner = None
                            if clean_mode and clean_tmp_dir is not None:
                                shutil.rmtree(clean_tmp_dir, ignore_errors=True)

                    with state.lock:
                        if state.upgrade_in_progress:
                            self._send_json({"error": "正在执行软件升级，请等待升级完成后再启动分割"}, 409)
                            return
                        if state.job_status.get("state") == "running":
                            self._send_json({"error": "已有分割任务在运行"}, 409)
                            return
                        state.job_status = {"state": "running", "progress": 1, "message": "正在初始化分割任务..."}
                    threading.Thread(target=_bg_seg, daemon=True).start()
                    self._send_json({"ok": True, "state": "running"})
                    return

                if path == "/api/segment/cancel":
                    if state.active_runner is not None:
                        state.active_runner.cancel()
                    self._send_json({"ok": True})
                    return

                if path == "/api/session/save":
                    saved_sess = state.save_last_session(body if isinstance(body, dict) else {})
                    self._send_json({"ok": True, "session": saved_sess})
                    return

                if path == "/api/load-folder":
                    folder_raw = str(body.get("folder") or body.get("path") or "").strip()
                    recursive = body.get("recursive") is True
                    if not folder_raw:
                        self._send_json({"error": "未提供文件夹路径"}, 400)
                        return
                    fp = Path(folder_raw)
                    if not fp.exists() or not fp.is_dir():
                        self._send_json({"error": f"文件夹不存在或无效: {fp}"}, 404)
                        return
                    cases, scan_meta = scan_medical_folder_bounded(fp, recursive=recursive)
                    with state.lock:
                        state.batch_folder_cases = cases
                    state.save_last_session({"last_batch_folder": str(fp.resolve()), "scan_recursive": False})
                    self._send_json({
                        "ok": True,
                        "folder": str(fp.resolve()),
                        "recursive": recursive,
                        "count": len(cases),
                        "cases": cases,
                        "truncated": scan_meta.get("truncated", False),
                        "reason": scan_meta.get("reason", ""),
                        "scanned_entries": scan_meta.get("scanned_entries", 0),
                    })
                    return

                if path == "/api/inspect-drop":
                    raw_paths = body.get("paths") or []
                    if isinstance(raw_paths, str):
                        raw_paths = [raw_paths]
                    if not isinstance(raw_paths, list) or not raw_paths:
                        self._send_json({"error": "未收到拖入的文件或文件夹路径"}, 400)
                        return
                    recursive = body.get("recursive") is True

                    def _is_dicom_file(fp_chk: Path) -> bool:
                        if fp_chk.suffix.lower() in DICOM_EXTS:
                            return True
                        try:
                            with open(fp_chk, "rb") as fh:
                                fh.seek(128)
                                return fh.read(4) == b"DICM"
                        except Exception:
                            return False

                    def _classify_file_kind(fp_chk: Path) -> Optional[str]:
                        low = fp_chk.name.lower()
                        if any(low.endswith(ext) for ext in VOLUME_EXTS):
                            return "volume"
                        if any(low.endswith(ext) for ext in IMAGE_2D_EXTS):
                            return "image_2d"
                        if _is_dicom_file(fp_chk):
                            return "dicom_file"
                        return None

                    valid_paths: List[Path] = []
                    seen_drop: Set[str] = set()
                    max_drop_items = 2000
                    drop_truncated = len(raw_paths) > max_drop_items
                    for item in raw_paths[:max_drop_items]:
                        s = str(item or "").strip()
                        if not s:
                            continue
                        try:
                            p = Path(s)
                            if not p.exists():
                                continue
                            rp = p.resolve()
                            key = os.path.realpath(str(rp)).lower()
                        except OSError:
                            continue
                        if key not in seen_drop:
                            seen_drop.add(key)
                            valid_paths.append(rp)

                    if not valid_paths:
                        self._send_json({"error": "拖入的路径不存在或无法访问"}, 404)
                        return

                    if len(valid_paths) == 1:
                        single = valid_paths[0]
                        if single.is_file():
                            fk = _classify_file_kind(single)
                            if not fk:
                                self._send_json(
                                    {"error": f"不支持的文件格式：{single.name}（支持 .nii.gz/.nii/.nrrd/.mha/.mhd/.dcm/.png/.jpg 等医学影像）"},
                                    400,
                                )
                                return
                            self._send_json({
                                "ok": True,
                                "action": "single_file",
                                "kind": fk,
                                "path": str(single),
                                "name": single.name,
                            })
                            return
                        if single.is_dir():
                            # Inspect top-level directory entries (bounded) to distinguish a pure DICOM series folder
                            # from a batch folder containing NIfTI/volumes/2D images or subdirectories.
                            has_dcm = False
                            has_non_dcm_med = False
                            has_subdirs = False
                            scan_incomplete = False
                            checked = 0
                            try:
                                with os.scandir(single) as it:
                                    for entry in it:
                                        checked += 1
                                        if checked > 2000:
                                            scan_incomplete = True
                                            break
                                        if entry.is_dir(follow_symlinks=False):
                                            has_subdirs = True
                                            continue
                                        if not entry.is_file(follow_symlinks=False):
                                            continue
                                        ep = Path(entry.path)
                                        low = entry.name.lower()
                                        if any(low.endswith(ext) for ext in VOLUME_EXTS + IMAGE_2D_EXTS):
                                            has_non_dcm_med = True
                                        elif not has_dcm and _is_dicom_file(ep):
                                            has_dcm = True
                            except OSError as dir_exc:
                                self._send_json({"error": f"无法读取拖入的文件夹：{dir_exc}"}, 403)
                                return
                            if has_dcm and not has_non_dcm_med and not has_subdirs and not scan_incomplete:
                                self._send_json({
                                    "ok": True,
                                    "action": "dicom_dir",
                                    "path": str(single),
                                    "name": single.name,
                                })
                                return
                            self._send_json({
                                "ok": True,
                                "action": "batch_folder",
                                "folder": str(single),
                                "name": single.name,
                            })
                            return

                    # Multiple dropped items:
                    # Only use the single-DICOM-series fast path when the drop list was NOT truncated
                    # and EVERY dropped file is a DICOM file from the exact same parent directory!
                    if (
                        not drop_truncated
                        and all(p.is_file() for p in valid_paths)
                        and len({p.parent for p in valid_paths}) == 1
                        and all(_is_dicom_file(p) for p in valid_paths)
                    ):
                        dcm_dir = valid_paths[0].parent
                        self._send_json({
                            "ok": True,
                            "action": "dicom_dir",
                            "path": str(dcm_dir),
                            "name": dcm_dir.name,
                        })
                        return

                    cases_drop: List[Dict[str, Any]] = []
                    seen_case_paths: Set[str] = set()
                    dcm_by_parent: Dict[str, List[Path]] = {}
                    any_scanner_truncated = drop_truncated
                    for p in valid_paths:
                        if p.is_dir():
                            sub_cases, sub_meta = scan_medical_folder_bounded(p, recursive=recursive)
                            if sub_meta.get("truncated"):
                                any_scanner_truncated = True
                            for sc in sub_cases:
                                raw_sc_p = str(sc.get("path") or "").strip()
                                if not raw_sc_p:
                                    continue
                                pk = os.path.realpath(raw_sc_p).lower()
                                if pk not in seen_case_paths:
                                    seen_case_paths.add(pk)
                                    cases_drop.append(sc)
                        elif p.is_file():
                            fk = _classify_file_kind(p)
                            if not fk:
                                continue
                            if fk == "dicom_file":
                                # Group dropped DICOM slices by parent folder into ONE dicom_series case per directory!
                                dkey = os.path.realpath(str(p.parent)).lower()
                                dcm_by_parent.setdefault(dkey, []).append(p)
                                continue
                            pk = os.path.realpath(str(p)).lower()
                            if pk in seen_case_paths:
                                continue
                            seen_case_paths.add(pk)
                            cid = derive_nnunet_case_id(p)
                            try:
                                sz_mb = round(p.stat().st_size / (1024 * 1024), 2)
                            except OSError:
                                sz_mb = 0.0
                            cases_drop.append({
                                "id": cid,
                                "name": p.name,
                                "path": str(p),
                                "kind": "image_2d" if fk == "image_2d" else "volume",
                                "modality_hint": "US" if fk == "image_2d" else "CT",
                                "file_count": 1,
                                "size_mb": sz_mb,
                            })

                    for dkey, dfiles in dcm_by_parent.items():
                        dparent = dfiles[0].parent.resolve()
                        if dkey in seen_case_paths:
                            continue
                        seen_case_paths.add(dkey)
                        total_bytes = 0
                        for df in dfiles:
                            try:
                                total_bytes += df.stat().st_size
                            except OSError:
                                pass
                        cases_drop.append({
                            "id": derive_nnunet_case_id(dparent),
                            "name": dparent.name,
                            "path": str(dparent),
                            "kind": "dicom_dir",
                            "modality_hint": "CT",
                            "file_count": len(dfiles),
                            "size_mb": round(total_bytes / (1024 * 1024), 2),
                        })

                    if not cases_drop:
                        self._send_json({"error": "拖入的项目中未找到支持的医学影像文件"}, 400)
                        return
                    if len(cases_drop) == 1:
                        only = cases_drop[0]
                        self._send_json({
                            "ok": True,
                            "action": "single_file" if Path(only["path"]).is_file() else "dicom_dir",
                            "path": only["path"],
                            "name": only["name"],
                        })
                        return
                    with state.lock:
                        state.batch_folder_cases = cases_drop
                    self._send_json({
                        "ok": True,
                        "action": "multi_files",
                        "count": len(cases_drop),
                        "cases": cases_drop,
                        "truncated": any_scanner_truncated,
                        "label": f"拖入 {len(cases_drop)} 个影像病例",
                    })
                    return

                if path == "/api/batch/start":
                    if state.get_status_snapshot("batch_status").get("state") == "running":
                        self._send_json({"error": "已有批量分割任务正在运行"}, 409)
                        return
                    cases_in = body.get("cases") or state.batch_folder_cases
                    if not isinstance(cases_in, list) or not cases_in:
                        self._send_json({"error": "请先选择包含医学影像的文件夹"}, 400)
                        return
                    model_queue = body.get("models")
                    if not isinstance(model_queue, list) or not model_queue:
                        self._send_json({"error": "请至少选择一个分割模型"}, 400)
                        return
                    for mq_chk in model_queue:
                        if is_forbidden_model(mq_chk):
                            self._send_json({"error": f"模型 {mq_chk.get('id')} 属于已排除的未公开数据集，禁止运行"}, 403)
                            return
                        eng_chk = str(mq_chk.get("engine") or "totalsegmentator")
                        if eng_chk not in state.engines:
                            self._send_json({"error": f"不支持的分割引擎: {eng_chk}"}, 400)
                            return
                    organization = str(body.get("organization") or "per_case").lower()
                    if organization in ("per_category", "separate"):
                        organization = "by_class"
                    elif organization in ("single_nifti", "merged"):
                        organization = "per_case"
                    if organization not in ("per_case", "by_class", "both"):
                        organization = "per_case"
                    naming_style = str(body.get("naming_style") or "nnunet").lower()
                    merge_strategy = str(body.get("merge_strategy") or "union").strip().lower()
                    if merge_strategy not in ("distinct", "union", "vote"):
                        merge_strategy = "union"
                    existing_policy = str(body.get("existing_policy") or "skip").lower()
                    if existing_policy not in ("skip", "overwrite"):
                        existing_policy = "skip"
                    deidentify = bool(body.get("privacy_deidentify", True))
                    clean_mode = bool(body.get("clean_mode", True))
                    custom_out_raw = str(body.get("output_dir") or "").strip()
                    batch_out_root = (
                        Path(custom_out_raw).resolve()
                        if custom_out_raw
                        else (state.outputs_root / f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
                    )
                    batch_out_root.mkdir(parents=True, exist_ok=True)
                    state.batch_cancel_flag = False

                    def _short_err(msg: Any) -> str:
                        txt = " ".join(str(msg or "").strip().splitlines()).strip()
                        return (txt[:180] + "...") if len(txt) > 180 else txt

                    def _is_systemic_runtime_error(exc: Exception) -> bool:
                        if isinstance(exc, FatalRuntimeError):
                            return True
                        msg_l = str(exc or "").lower()
                        systemic_markers = (
                            "docker desktop",
                            "docker daemon",
                            "未检测到 docker",
                            "未找到完整的 monai bundle",
                            "modulenotfounderror",
                            "no module named",
                            "cuda driver version is insufficient",
                            "nvidia driver on your system is too old",
                        )
                        return any(tok in msg_l for tok in systemic_markers)

                    def _bg_batch() -> None:
                        import hashlib

                        t0 = time.time()
                        total_steps = max(1, len(cases_in) * len(model_queue))
                        done_steps = 0
                        skipped_count = 0
                        completed_entries: List[Dict[str, Any]] = []
                        failed_items: List[Dict[str, Any]] = []
                        early_abort_reason = ""
                        raw_tmp_root = (
                            state.cache_root / f"_clean_batch_{uuid.uuid4().hex[:8]}"
                            if clean_mode
                            else (batch_out_root / "_raw_tmp")
                        )
                        state.set_status("batch_status", {
                            "state": "running",
                            "progress": 2,
                            "done": 0,
                            "total": total_steps,
                            "succeeded": 0,
                            "skipped": 0,
                            "failed": 0,
                            "unprocessed": total_steps,
                            "out_dir": str(batch_out_root),
                            "message": f"批量分割预检中：{len(cases_in)} 例 × {len(model_queue)} 模型...",
                        })
                        try:
                            # Pre-scan existing files in batch_out_root ONCE via os.scandir (~2ms for 2,000 files!)
                            existing_out_names: Optional[Set[str]] = None
                            if clean_mode and organization == "per_case" and batch_out_root.is_dir():
                                try:
                                    with os.scandir(str(batch_out_root)) as it_out:
                                        existing_out_names = {
                                            ent.name.lower()
                                            for ent in it_out
                                            if ent.is_file(follow_symlinks=False)
                                        }
                                except Exception:
                                    existing_out_names = None

                            # Include engine, task, and ALL prediction-affecting parameters in m_tag / merged_batch_tag
                            merge_multi_per_case = bool(len(model_queue) > 1 and organization == "per_case")
                            batch_model_specs: List[Tuple[Dict[str, Any], str, str, Dict[str, Any], List[str], str]] = []
                            for mq in model_queue:
                                m_eng_id = str(mq.get("engine") or "totalsegmentator")
                                m_task = str(mq.get("task") or "total")
                                m_params = dict(mq.get("params") or {})
                                roi_sub_raw = mq.get("roi_subset") or m_params.get("roi_subset") or []
                                roi_subset = [str(x).strip() for x in roi_sub_raw if str(x).strip()] if isinstance(roi_sub_raw, list) else []
                                if roi_subset:
                                    m_params["roi_subset"] = roi_subset
                                else:
                                    m_params.pop("roi_subset", None)
                                base_mtag = str(mq.get("id") or f"{m_eng_id}_{m_task}")
                                norm_params = {
                                    str(k): v
                                    for k, v in m_params.items()
                                    if k != "device"
                                    and v is not None
                                    and v is not False
                                    and v != ""
                                    and v != []
                                }
                                if roi_subset:
                                    norm_params["roi_subset"] = sorted(roi_subset)
                                reg_matches = False
                                try:
                                    reg_entry = state.weight_manager.get_model_entry(base_mtag)
                                    reg_matches = (
                                        str(reg_entry.get("engine") or "") == m_eng_id
                                        and str(reg_entry.get("task") or "") == m_task
                                    )
                                except KeyError:
                                    reg_matches = base_mtag == f"{m_eng_id}_{m_task}"
                                if norm_params or not reg_matches:
                                    sig_obj = {"engine": m_eng_id, "task": m_task, "params": norm_params}
                                    p_hash = hashlib.sha1(json.dumps(sig_obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:6]
                                    m_tag = f"{base_mtag}_{p_hash}"
                                else:
                                    m_tag = base_mtag
                                batch_model_specs.append((mq, m_eng_id, m_task, m_params, roi_subset, m_tag))

                            merged_sig_entries = [
                                {
                                    "id": str(mq.get("id") or ""),
                                    "engine": m_eng_id,
                                    "task": m_task,
                                    "params": {
                                        **{
                                            str(k): v
                                            for k, v in m_params.items()
                                            if k not in ("device", "roi_subset")
                                            and v is not None
                                            and v is not False
                                            and v != ""
                                            and v != []
                                        },
                                        **({"roi_subset": sorted(roi_subset)} if roi_subset else {}),
                                    },
                                }
                                for (mq, m_eng_id, m_task, m_params, roi_subset, _tag) in batch_model_specs
                            ]
                            merged_batch_tag = (
                                f"merged_{merge_strategy}_"
                                + hashlib.sha1(json.dumps(merged_sig_entries, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:8]
                                if merge_multi_per_case
                                else ""
                            )

                            # Fast O(1) pre-filter of all already-completed cases BEFORE preflighting engines!
                            # Skipping 1,100+ done labels completes in <0.15s instead of waiting for engine/gzip scans.
                            clean_saved_count = 0
                            clean_class_dirs: Set[str] = set()
                            latest_completed_seq = 0
                            latest_completed_case: Optional[Dict[str, Any]] = None
                            active_case_seq = 0
                            live_completed_ids: List[str] = []
                            live_completed_seen: Set[str] = set()
                            live_skipped_ids: List[str] = []
                            live_skipped_seen: Set[str] = set()

                            cases_to_run: List[Tuple[int, Path, str, List[Tuple[Dict[str, Any], str, str, Dict[str, Any], List[str], str]]]] = []
                            for c_idx, c_item in enumerate(cases_in, start=1):
                                if state.batch_cancel_flag:
                                    break
                                c_path = Path(str(c_item.get("path") or ""))
                                c_id = str(c_item.get("id") or f"case_{c_idx:03d}")
                                if not c_path.exists():
                                    failed_items.append({"case_id": c_id, "error": f"路径不存在: {c_path}"})
                                    done_steps += len(model_queue)
                                    continue

                                if existing_policy == "skip":
                                    if merge_multi_per_case:
                                        already_merged = (
                                            state.has_clean_existing_label(
                                                batch_out_root, c_id, merged_batch_tag, naming_style, str(c_path),
                                                organization="per_case", existing_names=existing_out_names,
                                            )
                                            if clean_mode
                                            else should_skip_existing_case(
                                                batch_out_root, c_id, merged_batch_tag, naming_style=naming_style, source_path=str(c_path)
                                            )
                                        )
                                        if already_merged:
                                            skipped_count += 1
                                            done_steps += len(batch_model_specs)
                                            if c_id not in live_skipped_seen:
                                                live_skipped_seen.add(c_id)
                                                live_skipped_ids.append(c_id)
                                            continue
                                        pending_models = list(batch_model_specs)
                                    else:
                                        pending_models = []
                                        for spec_item in batch_model_specs:
                                            mq, m_eng_id, m_task, m_params, roi_subset, m_tag = spec_item
                                            already_done = (
                                                state.has_clean_existing_label(
                                                    batch_out_root, c_id, m_tag, naming_style, str(c_path),
                                                    organization=organization, existing_names=existing_out_names,
                                                )
                                                if clean_mode
                                                else should_skip_existing_case(
                                                    batch_out_root, c_id, m_tag, naming_style=naming_style, source_path=str(c_path)
                                                )
                                            )
                                            if already_done:
                                                skipped_count += 1
                                                done_steps += 1
                                                if c_id not in live_skipped_seen:
                                                    live_skipped_seen.add(c_id)
                                                    live_skipped_ids.append(c_id)
                                                continue
                                            pending_models.append(spec_item)
                                        if not pending_models:
                                            continue
                                else:
                                    pending_models = list(batch_model_specs)
                                cases_to_run.append((c_idx, c_path, c_id, pending_models))

                            if skipped_count > 0:
                                state.update_status("batch_status", {
                                    "progress": max(3, int(90 * done_steps / total_steps)),
                                    "done": done_steps,
                                    "succeeded": 0,
                                    "skipped": skipped_count,
                                    "failed": len(failed_items),
                                    "unprocessed": max(0, total_steps - done_steps),
                                    "skipped_case_ids": live_skipped_ids[-5000:],
                                    "message": f"极速跳过已有标签 {skipped_count} 例，待推理 {len(cases_to_run)} 例...",
                                })

                            # Only pre-flight engines if there are actually remaining cases to infer!
                            if cases_to_run and not state.batch_cancel_flag:
                                unique_engines = list(dict.fromkeys(
                                    m_eng_id
                                    for (_ci, _cp, _cid, p_mods) in cases_to_run
                                    for (_mq, m_eng_id, _mt, _mp, _rs, _tag) in p_mods
                                ))
                                resolved_runtime_labels: List[str] = []
                                for u_eng in unique_engines:
                                    _rmode, _rlabel = preflight_engine_runtime(state.project_root, state.app_config, u_eng)
                                    resolved_runtime_labels.append(_rlabel)
                                state.update_status("batch_status", {
                                    "progress": max(4, int(90 * done_steps / total_steps)),
                                    "message": f"运行环境就绪（{', '.join(dict.fromkeys(resolved_runtime_labels))}），已跳过 {skipped_count} 例，开始推理剩余 {len(cases_to_run)} 例...",
                                })

                            for c_idx, c_path, c_id, pending_models in cases_to_run:
                                if state.batch_cancel_flag or early_abort_reason:
                                    break

                                try:
                                    work_dir = state.cache_root / "_batch_inputs"
                                    work_dir.mkdir(parents=True, exist_ok=True)
                                    conv_p = work_dir / f"{c_id}_{hashlib.sha1(str(c_path).encode('utf-8', 'ignore')).hexdigest()[:6]}.nii.gz"
                                    working_in, _ = load_or_convert_to_nifti(c_path, conv_p)
                                except Exception as exc:
                                    # Case-specific load failure: record and continue remaining valid cases
                                    failed_items.append({"case_id": c_id, "error": f"加载失败: {exc}"})
                                    done_steps += len(pending_models)
                                    continue

                                case_merge_inputs: List[Dict[str, Any]] = []
                                case_merge_failed = False
                                active_case_seq += 1
                                cur_active_case = {
                                    "case_id": c_id,
                                    "path": str(c_path),
                                    "seq": active_case_seq,
                                }

                                for mq, m_eng_id, m_task, m_params, roi_subset, m_tag in pending_models:
                                    if state.batch_cancel_flag or early_abort_reason:
                                        case_merge_failed = True
                                        break

                                    state.update_status("batch_status", {
                                        "progress": max(4, int(90 * done_steps / total_steps)),
                                        "done": done_steps,
                                        "succeeded": clean_saved_count if clean_mode else len(completed_entries),
                                        "skipped": skipped_count,
                                        "failed": len(failed_items),
                                        "unprocessed": max(0, total_steps - done_steps),
                                        "active_case": cur_active_case,
                                        "message": f"[{c_idx}/{len(cases_in)}] 正在分割 {c_id} ({m_tag})（已跳过 {skipped_count} · 成功 {clean_saved_count if clean_mode else len(completed_entries)}）...",
                                    })
                                    raw_sub_dir = raw_tmp_root / c_id / m_tag
                                    try:
                                        eng = state.engines[m_eng_id]
                                        base_mid = str(mq.get("id") or "")
                                        if bool(body.get("auto_download", True)) and base_mid:
                                            try:
                                                m_entry = state.weight_manager.get_model_entry(base_mid)
                                                if not eng.check_model_installed(m_entry) and (
                                                    m_entry.get("download_mode") == "totalseg_builtin"
                                                    or m_entry.get("download_url")
                                                    or m_entry.get("hf_bundle_repo")
                                                    or m_entry.get("hf_nnunet_repo")
                                                ):
                                                    state.update_status("batch_status", {"message": f"[{c_idx}/{len(cases_in)}] {base_mid} 本地缺权重，正在自动下载..."})
                                                    state.weight_manager.download_model(base_mid)
                                            except KeyError:
                                                pass
                                        raw_sub_dir.mkdir(parents=True, exist_ok=True)
                                        res, _exec_lbl = execute_engine_job(
                                            project_root=state.project_root,
                                            app_config=state.app_config,
                                            engine_id=m_eng_id,
                                            payload={
                                                "action": "infer",
                                                "engine": m_eng_id,
                                                "weights_dir": str(eng.weights_dir),
                                                "source_dir": str(eng.source_dir) if eng.source_dir else None,
                                                "input_path": str(working_in),
                                                "output_dir": str(raw_sub_dir),
                                                "task": m_task,
                                                "params": m_params,
                                            },
                                            progress_cb=lambda p, msg, _ci=c_idx, _cn=len(cases_in), _cid=c_id, _t=m_tag: state.update_status("batch_status", {
                                                "message": f"[{_ci}/{_cn}] {_cid} ({_t}): {msg}"
                                            }),
                                            on_runner_created=lambda r: setattr(state, "active_batch_runner", r),
                                        )
                                        pmask_i = Path(str(res.get("primary_mask_path") or ""))
                                        if not pmask_i.is_file():
                                            raise RuntimeError(f"引擎未返回有效分割掩膜文件 ({m_tag})")
                                        lm_i = {int(k): v for k, v in (res.get("label_map") or {}).items()}
                                        if roi_subset:
                                            keep_ids = _resolve_roi_label_ids(lm_i, roi_subset)
                                            if not keep_ids:
                                                raise ValueError(
                                                    f"模型 {m_tag} 的子标签过滤 {roi_subset} 未匹配到任何有效标签，已中止以避免误合入全量掩膜。"
                                                )
                                            pmask_i = _filter_mask_file_by_roi(pmask_i, raw_sub_dir / "segmentation_roi_filtered.nii.gz", keep_ids)
                                            lm_i = {k: v for k, v in lm_i.items() if k in keep_ids}
                                        if merge_multi_per_case:
                                            case_merge_inputs.append({"task_tag": m_tag, "mask_path": pmask_i, "label_map": lm_i})
                                            done_steps += 1
                                            continue

                                        entry_obj = {
                                            "case_id": c_id,
                                            "task_tag": m_tag,
                                            "source_path": str(c_path.resolve()),
                                            "mask_path": pmask_i,
                                            "label_map": lm_i,
                                        }
                                        if clean_mode:
                                            # Incremental crash/cancel-safe save: immediately write pure .nii.gz to batch_out_root and discard temp!
                                            c_res = organize_batch_labels_clean(
                                                [entry_obj],
                                                out_dir=batch_out_root,
                                                organization=organization,
                                                naming_style=naming_style,
                                                deidentify=deidentify,
                                                conflict_check_fn=state.is_clean_target_conflicting,
                                            )
                                            w_recs = c_res.get("written_records") or []
                                            state.record_generated_labels(w_recs)
                                            for wr in w_recs:
                                                if organization == "by_class":
                                                    clean_class_dirs.add(Path(wr["path"]).parent.name)
                                            saved_live_mask = str(w_recs[0]["path"]) if w_recs else ""
                                            clean_saved_count += 1
                                            shutil.rmtree(raw_sub_dir, ignore_errors=True)
                                        else:
                                            saved_live_mask = str(pmask_i.resolve())
                                            completed_entries.append(entry_obj)

                                        latest_completed_seq += 1
                                        if c_id not in live_completed_seen:
                                            live_completed_seen.add(c_id)
                                            live_completed_ids.append(c_id)
                                        latest_completed_case = {
                                            "seq": latest_completed_seq,
                                            "case_id": c_id,
                                            "path": str(c_path.resolve()),
                                            "mask_path": saved_live_mask,
                                            "batch_out_dir": str(batch_out_root),
                                            "task_tag": m_tag,
                                            "index": c_idx,
                                            "total_cases": len(cases_in),
                                        }
                                        state.update_status("batch_status", {
                                            "progress": max(4, int(90 * (done_steps + 1) / total_steps)),
                                            "done": done_steps + 1,
                                            "succeeded": clean_saved_count if clean_mode else len(completed_entries),
                                            "skipped": skipped_count,
                                            "failed": len(failed_items),
                                            "unprocessed": max(0, total_steps - (done_steps + 1)),
                                            "latest_completed_case": latest_completed_case,
                                            "completed_case_ids": live_completed_ids[-5000:],
                                            "skipped_case_ids": live_skipped_ids[-5000:],
                                            "message": f"[{c_idx}/{len(cases_in)}] 已完成 {c_id}（已跳过 {skipped_count} · 成功 {clean_saved_count if clean_mode else len(completed_entries)}）",
                                        })
                                    except Exception as exc:
                                        shutil.rmtree(raw_sub_dir, ignore_errors=True)
                                        failed_items.append({"case_id": c_id, "task_tag": m_tag, "error": str(exc)})
                                        case_merge_failed = True
                                        if _is_systemic_runtime_error(exc):
                                            early_abort_reason = _short_err(exc)
                                    done_steps += 1

                                # Multi-model per-case merge: fuse ALL selected models' masks for c_id into ONE single NIfTI!
                                if merge_multi_per_case:
                                    merge_tmp_dir = raw_tmp_root / c_id / "_merged"
                                    if not case_merge_failed and len(case_merge_inputs) == len(pending_models):
                                        try:
                                            composed_b = compose_multi_task_outputs(
                                                case_merge_inputs,
                                                merge_tmp_dir,
                                                mode="single_nifti",
                                                deidentify=deidentify,
                                                naming_style=naming_style,
                                                case_prefix=c_id,
                                                source_path=str(c_path.resolve()),
                                                merge_strategy=merge_strategy,
                                            )
                                            merged_mp = Path(str(composed_b.get("merged_mask_path") or ""))
                                            if not merged_mp.is_file():
                                                raise RuntimeError("多模型标签合并未生成有效 NIfTI 文件")
                                            merged_lm_b = {int(k): v for k, v in (composed_b.get("merged_label_map") or {}).items()}
                                            merged_entry = {
                                                "case_id": c_id,
                                                "task_tag": merged_batch_tag,
                                                "source_path": str(c_path.resolve()),
                                                "mask_path": merged_mp,
                                                "label_map": merged_lm_b,
                                            }
                                            if clean_mode:
                                                c_res = organize_batch_labels_clean(
                                                    [merged_entry],
                                                    out_dir=batch_out_root,
                                                    organization="per_case",
                                                    naming_style=naming_style,
                                                    deidentify=deidentify,
                                                    conflict_check_fn=state.is_clean_target_conflicting,
                                                )
                                                w_recs = c_res.get("written_records") or []
                                                state.record_generated_labels(w_recs)
                                                saved_live_mask = str(w_recs[0]["path"]) if w_recs else ""
                                                clean_saved_count += 1
                                                shutil.rmtree(raw_tmp_root / c_id, ignore_errors=True)
                                            else:
                                                saved_live_mask = str(merged_mp.resolve())
                                                completed_entries.append(merged_entry)
                                            latest_completed_seq += 1
                                            if c_id not in live_completed_seen:
                                                live_completed_seen.add(c_id)
                                                live_completed_ids.append(c_id)
                                            latest_completed_case = {
                                                "seq": latest_completed_seq,
                                                "case_id": c_id,
                                                "path": str(c_path.resolve()),
                                                "mask_path": saved_live_mask,
                                                "batch_out_dir": str(batch_out_root),
                                                "task_tag": merged_batch_tag,
                                                "index": c_idx,
                                                "total_cases": len(cases_in),
                                            }
                                            state.update_status("batch_status", {
                                                "progress": max(4, int(90 * done_steps / total_steps)),
                                                "done": done_steps,
                                                "succeeded": clean_saved_count if clean_mode else len(completed_entries),
                                                "skipped": skipped_count,
                                                "failed": len(failed_items),
                                                "unprocessed": max(0, total_steps - done_steps),
                                                "latest_completed_case": latest_completed_case,
                                                "completed_case_ids": live_completed_ids[-5000:],
                                                "skipped_case_ids": live_skipped_ids[-5000:],
                                                "message": f"[{c_idx}/{len(cases_in)}] 已完成 {c_id}（{len(pending_models)} 模型合并完成 · 成功 {clean_saved_count if clean_mode else len(completed_entries)}）",
                                            })
                                        except Exception as merge_exc:
                                            shutil.rmtree(raw_tmp_root / c_id, ignore_errors=True)
                                            failed_items.append({"case_id": c_id, "task_tag": merged_batch_tag, "error": f"多模型合并失败: {merge_exc}"})
                                    else:
                                        shutil.rmtree(raw_tmp_root / c_id, ignore_errors=True)

                            manifest = None
                            manifest_persisted = False
                            if clean_mode:
                                manifest_persisted = True
                                succeeded_total = clean_saved_count
                            else:
                                succeeded_total = len(completed_entries)
                                if completed_entries:
                                    state.update_status("batch_status", {
                                        "progress": 94,
                                        "message": f"正在按「{organization}」整理 {len(completed_entries)} 份脱敏标签...",
                                    })
                                    manifest = organize_batch_labels(
                                        completed_entries,
                                        out_dir=batch_out_root,
                                        organization=organization,
                                        naming_style=naming_style,
                                        deidentify=deidentify,
                                    )
                                    mp_str = manifest.get("manifest_path") if isinstance(manifest, dict) else None
                                    manifest_persisted = bool(mp_str and Path(mp_str).is_file())

                            # Remove temporary raw inference staging cleanly
                            if not completed_entries or manifest_persisted:
                                shutil.rmtree(raw_tmp_root, ignore_errors=True)
                                if not clean_mode and latest_completed_case is not None:
                                    latest_completed_case = dict(latest_completed_case)
                                    latest_completed_case["mask_path"] = ""

                            unprocessed_count = max(0, total_steps - done_steps)
                            errors_report_path: Optional[str] = None
                            if failed_items or unprocessed_count > 0:
                                # In clean mode, keep batch_out_root 100% pure (.nii.gz only) by writing error log inside cache/
                                err_file = (
                                    state.cache_root / f"batch_errors_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                                    if clean_mode
                                    else (batch_out_root / "batch_errors.json")
                                )
                                err_file.parent.mkdir(parents=True, exist_ok=True)
                                err_file.write_text(
                                    json.dumps(
                                        {
                                            "failed_count": len(failed_items),
                                            "unprocessed_count": unprocessed_count,
                                            "early_abort_reason": early_abort_reason,
                                            "failed_items": failed_items[:200],
                                        },
                                        ensure_ascii=False,
                                        indent=2,
                                    ),
                                    encoding="utf-8",
                                )
                                errors_report_path = str(err_file)

                            state.last_output_dir = str(batch_out_root)
                            elapsed = round(time.time() - t0, 1)
                            first_err = _short_err(failed_items[0]["error"]) if failed_items else ""
                            unproc_txt = f" · 未处理 {unprocessed_count}" if unprocessed_count > 0 else ""

                            if state.batch_cancel_flag:
                                final_state = "cancelled"
                                final_msg = f"批量任务已取消（成功 {succeeded_total}，跳过 {skipped_count}，失败 {len(failed_items)}{unproc_txt}）"
                            elif succeeded_total == 0 and failed_items:
                                final_state = "failed"
                                reason_txt = early_abort_reason or first_err
                                final_msg = f"批量分割失败（成功 0 · 跳过 {skipped_count} · 失败 {len(failed_items)}{unproc_txt}）：{reason_txt}"
                            elif early_abort_reason:
                                final_state = "failed"
                                final_msg = f"批量因环境错误中止（成功 {succeeded_total} · 跳过 {skipped_count} · 失败 {len(failed_items)}{unproc_txt}）：{early_abort_reason}"
                            else:
                                final_state = "completed"
                                err_hint = f" · 首个错误：{first_err}" if first_err else ""
                                final_msg = (
                                    f"批量完成！成功 {succeeded_total} 项 · 跳过 {skipped_count} · "
                                    f"失败 {len(failed_items)} · 耗时 {elapsed}s{err_hint}"
                                )

                            state.set_status("batch_status", {
                                "state": final_state,
                                "progress": 100 if final_state == "completed" else int(90 * done_steps / total_steps),
                                "done": done_steps,
                                "total": total_steps,
                                "succeeded": succeeded_total,
                                "skipped": skipped_count,
                                "failed": len(failed_items),
                                "unprocessed": unprocessed_count,
                                "first_error": first_err,
                                "errors_report_path": errors_report_path,
                                "failed_items": failed_items[:50],
                                "out_dir": str(batch_out_root),
                                "active_case": None,
                                "latest_completed_case": latest_completed_case,
                                "completed_case_ids": live_completed_ids[-5000:],
                                "skipped_case_ids": live_skipped_ids[-5000:],
                                "manifest_path": manifest.get("manifest_path") if manifest else None,
                                "class_count": len(clean_class_dirs) if clean_mode else (manifest.get("class_count", 0) if manifest else 0),
                                "message": final_msg,
                            })
                        except Exception as exc:
                            shutil.rmtree(raw_tmp_root, ignore_errors=True)
                            err_txt = _short_err(exc)
                            state.set_status("batch_status", {
                                "state": "failed",
                                "progress": 0,
                                "done": done_steps,
                                "total": total_steps,
                                "succeeded": len(completed_entries),
                                "skipped": skipped_count,
                                "failed": max(1, len(failed_items)),
                                "unprocessed": max(0, total_steps - done_steps),
                                "first_error": err_txt,
                                "out_dir": str(batch_out_root),
                                "message": f"批量分割无法启动（未处理 {total_steps} 项）：{err_txt}",
                            })
                        finally:
                            state.active_batch_runner = None

                    new_ptok = state.bump_preview_token()
                    init_total = max(1, len(cases_in) * len(model_queue))
                    with state.lock:
                        if state.upgrade_in_progress:
                            self._send_json({"error": "正在执行软件升级，请等待升级完成后再启动批量分割"}, 409)
                            return
                        if state.batch_status.get("state") == "running":
                            self._send_json({"error": "已有批量分割任务正在运行"}, 409)
                            return
                        state.batch_status = {
                            "state": "running",
                            "progress": 1,
                            "done": 0,
                            "total": init_total,
                            "succeeded": 0,
                            "skipped": 0,
                            "failed": 0,
                            "unprocessed": init_total,
                            "out_dir": str(batch_out_root),
                            "message": f"批量分割预检中：{len(cases_in)} 例 × {len(model_queue)} 模型...",
                        }
                    threading.Thread(target=_bg_batch, daemon=True).start()
                    self._send_json({"ok": True, "state": "running", "out_dir": str(batch_out_root), "preview_token": new_ptok})
                    return

                if path == "/api/batch/cancel":
                    state.batch_cancel_flag = True
                    if state.active_batch_runner is not None:
                        state.active_batch_runner.cancel()
                    self._send_json({"ok": True})
                    return

                if path == "/api/batch/preview-cancel":
                    ptok = state.bump_preview_token()
                    self._send_json({"ok": True, "preview_token": ptok})
                    return

                def _resolve_label_map_for_mask(mask_p: Path, model_id: str = "") -> Dict[int, Dict[str, str]]:
                    lm_out: Dict[int, Dict[str, str]] = {}
                    # 1. Try sibling label_index.json or parent batch_label_manifest.json
                    for cand_j in (
                        mask_p.parent / "label_index.json",
                        mask_p.parent.parent / "batch_label_manifest.json",
                        mask_p.parent.parent.parent / "batch_label_manifest.json",
                    ):
                        if cand_j.is_file():
                            try:
                                jd = json.loads(cand_j.read_text(encoding="utf-8"))
                                lbls = jd.get("labels") or {}
                                if isinstance(lbls, dict) and len(lbls) > 1:
                                    for k_s, v_s in lbls.items():
                                        if str(k_s).isdigit() and int(k_s) > 0:
                                            lm_out[int(k_s)] = {"key": str(v_s), "en": str(v_s), "zh": str(v_s)}
                                    break
                            except Exception:
                                pass
                    # 2. Enrich bilingual Chinese/English labels from model_id if available
                    if model_id:
                        try:
                            entry = state.weight_manager.get_model_entry(model_id)
                            eng = state.engines.get(str(entry.get("engine") or ""))
                            if eng:
                                rich = eng.get_label_map(str(entry.get("task") or "")) or {}
                                for k_i, v_i in rich.items():
                                    lm_out[int(k_i)] = v_i if isinstance(v_i, dict) else {"key": str(v_i), "en": str(v_i), "zh": str(v_i)}
                        except Exception:
                            pass
                    return lm_out

                def _find_case_mask(case_id: str, batch_out_dir_raw: str = "", source_path: str = "") -> Optional[Path]:
                    from label_composer import _safe_case_id

                    cid = _safe_case_id(case_id)
                    pref_name = derive_default_label_filename(cid, source_path=source_path, naming_style="nnunet")
                    cand_names = list(dict.fromkeys([
                        pref_name,
                        f"{cid}.nii.gz",
                        f"{cid}_label.nii.gz",
                        f"{cid}_trans.nii.gz",
                        f"{cid}_mask.nii.gz",
                    ]))
                    search_roots: List[Path] = []
                    if batch_out_dir_raw:
                        search_roots.append(Path(batch_out_dir_raw).resolve())
                    if state.last_output_dir:
                        search_roots.append(Path(state.last_output_dir).resolve())
                    search_roots.append(state.outputs_root.resolve())

                    for sr in search_roots:
                        if not sr.exists():
                            continue
                        direct_cands: List[Path] = []
                        for nm in cand_names:
                            direct_cands.append(sr / "labels" / nm)
                            direct_cands.append(sr / cid / nm)
                            direct_cands.append(sr / nm)
                        for c in direct_cands:
                            if c.is_file() and c.stat().st_size > 0:
                                return c
                        pc_dir = sr / "per_case" / cid
                        if pc_dir.is_dir():
                            for pattern in cand_names:
                                hit = next((p for p in sorted(pc_dir.rglob(pattern)) if p.is_file() and p.stat().st_size > 0), None)
                                if hit:
                                    return hit
                    return None

                if path == "/api/load-mask":
                    mp_raw = str(body.get("path") or "").strip()
                    if not mp_raw:
                        self._send_json({"error": "未提供标签文件路径"}, 400)
                        return
                    mp = Path(mp_raw)
                    if not mp.is_file():
                        self._send_json({"error": f"标签文件不存在: {mp}"}, 404)
                        return
                    model_id = str(body.get("model_id") or "").strip()
                    expected_gen = body.get("expected_view_gen")
                    with state.lock:
                        snap_gen = state.view_generation
                        if expected_gen is not None and int(expected_gen) != snap_gen:
                            self._send_json({"error": "视图已切换，已忽略过期的标签载入请求"}, 409)
                            return
                        vol_ref = state.volume
                        aff_ref = state.affine.copy() if state.affine is not None else None
                    use_mp = mp
                    if not str(mp).lower().endswith((".nii", ".nii.gz")):
                        conv_m = state.cache_root / f"_loaded_mask_{uuid.uuid4().hex[:6]}.nii.gz"
                        use_mp, _ = load_or_convert_to_nifti(mp, conv_m)
                    nii_chk = nib.as_closest_canonical(nib.load(str(use_mp)))
                    m_shape = tuple(int(x) for x in nii_chk.shape[:3])
                    if vol_ref is not None:
                        v_shape = tuple(int(x) for x in vol_ref.shape[:3])
                        if v_shape != m_shape:
                            self._send_json(
                                {"error": f"标签尺寸 {m_shape} 与当前影像 {v_shape} 不一致，请先载入对应的原始影像。"},
                                400,
                            )
                            return
                        if aff_ref is not None and not np.allclose(aff_ref, nii_chk.affine, rtol=0.0, atol=1e-2):
                            self._send_json(
                                {"error": "标签的空间几何（体素间距/方向矩阵）与当前影像不一致，已拒绝错位叠加。"},
                                400,
                            )
                            return
                    lm = _resolve_label_map_for_mask(mp, model_id=model_id)
                    with state.lock:
                        if state.view_generation != snap_gen:
                            self._send_json({"error": "载入期间当前影像已切换，已取消过期叠加"}, 409)
                            return
                    msk_info = state.load_mask(use_mp, label_map=lm)
                    with state.lock:
                        state.current_mask_path = mp.resolve()
                    rows: List[Dict[str, Any]] = []
                    bio: Dict[str, Any] = {}
                    if state.current_working_nifti is not None:
                        mod = state.current_io_meta.get("modality", "CT")
                        rows = compute_mask_statistics(state.current_working_nifti, use_mp, label_names=lm, modality=mod)
                        bio = compute_clinical_biomarkers(
                            rows, state.current_working_nifti, use_mp, modality=mod,
                            hu_verified=bool(state.current_io_meta.get("hu_verified", False)),
                        )
                        state.stats_rows = rows
                        state.biomarkers = bio
                    self._send_json({
                        "ok": True,
                        "mask": msk_info,
                        "mask_path": str(mp.resolve()),
                        "stats": rows,
                        "biomarkers": bio,
                        "can_delete": state.is_deletable_output_path(mp),
                    })
                    return

                if path == "/api/batch/preview-case":
                    c_path_raw = str(body.get("path") or "").strip()
                    c_id = str(body.get("case_id") or "").strip()
                    batch_out_raw = str(body.get("batch_out_dir") or "").strip()
                    model_id = str(body.get("model_id") or "").strip()
                    mask_path_raw = str(body.get("mask_path") or "").strip()
                    image_only = bool(body.get("image_only", False))
                    min_tok_raw = body.get("preview_token")
                    min_tok = int(min_tok_raw) if isinstance(min_tok_raw, int) else None
                    if not c_path_raw:
                        self._send_json({"error": "未提供病例影像路径"}, 400)
                        return
                    cp = Path(c_path_raw)
                    if not cp.exists():
                        self._send_json({"error": f"病例影像不存在: {cp}"}, 404)
                        return
                    if not c_id:
                        c_id = derive_nnunet_case_id(cp)
                    # Server-authoritative monotonic token check & claim (prevents out-of-order / previous-page-load overwrites)
                    with state.lock:
                        if min_tok is not None and min_tok < state._preview_token:
                            self._send_json({"ok": False, "stale": True, "preview_token": state._preview_token, "error": "已忽略过期的病例预览请求"}, 409)
                            return
                        state._preview_token += 1
                        my_token = state._preview_token
                    found_mask = None
                    if not image_only:
                        if mask_path_raw:
                            cand_mp = Path(mask_path_raw)
                            allowed_preview_roots = [state.outputs_root, state.cache_root]
                            if batch_out_raw:
                                allowed_preview_roots.append(Path(batch_out_raw))
                            if state.last_output_dir:
                                allowed_preview_roots.append(Path(state.last_output_dir))
                            with state.lock:
                                allowed_preview_roots.extend(list(state._browse_allowed_roots))
                            if cand_mp.is_file() and any(state._canonical_in_root(cand_mp, rt) for rt in allowed_preview_roots):
                                found_mask = cand_mp.resolve()
                        if found_mask is None:
                            found_mask = _find_case_mask(c_id, batch_out_dir_raw=batch_out_raw, source_path=str(cp))
                    try:
                        lm = _resolve_label_map_for_mask(found_mask, model_id=model_id) if (found_mask is not None and found_mask.is_file()) else None
                        img_res, msk_info, rows, bio = state.load_case_preview_atomic(
                            cp,
                            found_mask if (found_mask is not None and found_mask.is_file()) else None,
                            label_map=lm,
                            expected_preview_token=my_token,
                        )
                        can_del = state.is_deletable_output_path(found_mask) if (msk_info is not None and found_mask is not None) else False
                    except _StalePreviewError:
                        self._send_json({"ok": False, "stale": True, "preview_token": state._preview_token, "error": "已忽略过期的病例预览请求"}, 409)
                        return
                    self._send_json({
                        "ok": True,
                        "case_id": c_id,
                        "image": img_res,
                        "has_mask": msk_info is not None,
                        "mask": msk_info,
                        "mask_path": str(found_mask) if found_mask else None,
                        "stats": rows,
                        "biomarkers": bio,
                        "can_delete": can_del,
                        "preview_token": my_token,
                    })
                    return

                if path == "/api/browse/scan-pairs":
                    from gallery_manager import _canonical_case_stem, _classify_vol_role, _is_vol_file

                    raw_paths = body.get("paths") or []
                    if not isinstance(raw_paths, list):
                        raw_paths = [str(raw_paths)]
                    img_dir_raw = str(body.get("image_dir") or "").strip()
                    lbl_dir_raw = str(body.get("label_dir") or "").strip()
                    recursive = bool(body.get("recursive", False))

                    img_map: Dict[str, Path] = {}
                    lbl_map: Dict[str, Path] = {}
                    order_keys: List[str] = []
                    seen_keys: Set[str] = set()
                    allowed_lbl_roots: List[Path] = []

                    def _iter_dir_vols(d: Path) -> List[Path]:
                        if not d.is_dir():
                            return []
                        if recursive:
                            out_p: List[Path] = []
                            for p_sub in sorted(d.rglob("*")):
                                if _is_vol_file(p_sub):
                                    out_p.append(p_sub)
                                    if len(out_p) >= 5000:
                                        break
                            return out_p
                        return [c for c in sorted(d.iterdir()) if _is_vol_file(c)]

                    def _reg(fp: Path, forced_role: Optional[str] = None) -> None:
                        if not _is_vol_file(fp):
                            return
                        role = forced_role or _classify_vol_role(fp)
                        stem = _canonical_case_stem(fp, role)
                        key = stem.lower()
                        if key not in seen_keys:
                            seen_keys.add(key)
                            order_keys.append(key)
                        if role == "image":
                            img_map.setdefault(key, fp)
                        else:
                            lbl_map[key] = fp
                            allowed_lbl_roots.append(fp.parent)

                    def _reg_label_dir(d_lbl: Path) -> None:
                        if not d_lbl.is_dir():
                            return
                        allowed_lbl_roots.append(d_lbl)
                        for c in _iter_dir_vols(d_lbl):
                            _reg(c, forced_role="label")
                        # Also detect per-case nested layout: <label_dir>/<case_id>/*mask*.nii.gz
                        if not recursive:
                            for sub in sorted(d_lbl.iterdir()):
                                if sub.is_dir():
                                    for c in sorted(sub.iterdir()):
                                        if _is_vol_file(c) and any(t in c.name.lower() for t in ("mask", "label", "seg", "deid")):
                                            _reg(c, forced_role="label")
                                            break

                    resolved_img_dir = ""
                    resolved_lbl_dir = ""
                    if img_dir_raw:
                        d_i = Path(img_dir_raw)
                        if d_i.is_dir():
                            resolved_img_dir = str(d_i.resolve())
                            for c in _iter_dir_vols(d_i):
                                _reg(c, forced_role="image")
                    if lbl_dir_raw:
                        d_l = Path(lbl_dir_raw)
                        if d_l.is_dir():
                            resolved_lbl_dir = str(d_l.resolve())
                            _reg_label_dir(d_l)

                    for raw_p in raw_paths:
                        s_p = str(raw_p).strip()
                        if not s_p:
                            continue
                        p = Path(s_p)
                        if not p.exists():
                            continue
                        if p.is_file():
                            _reg(p)
                        elif p.is_dir():
                            pname = p.name.lower()
                            if any(tok in pname for tok in ("label", "mask", "seg", "pred", "gt")):
                                resolved_lbl_dir = resolved_lbl_dir or str(p.resolve())
                                _reg_label_dir(p)
                            elif any(tok in pname for tok in ("imagestr", "imagests", "imagesval", "images", "raw")):
                                resolved_img_dir = resolved_img_dir or str(p.resolve())
                                for c in _iter_dir_vols(p):
                                    _reg(c, forced_role="image")
                            else:
                                resolved_img_dir = resolved_img_dir or str(p.resolve())
                                for c in _iter_dir_vols(p):
                                    _reg(c)

                    # Auto-discover sibling label folder when images were provided without an explicit label_dir
                    if img_map and not lbl_map:
                        sample_img = next(iter(img_map.values()))
                        grand = sample_img.parent.parent
                        if grand.is_dir():
                            for sib in sorted(grand.iterdir()):
                                if sib.is_dir() and any(tok in sib.name.lower() for tok in ("label", "mask", "seg", "pred")):
                                    _reg_label_dir(sib)
                                    if lbl_map:
                                        resolved_lbl_dir = str(sib.resolve())
                                        break
                    # Auto-discover sibling image folder when ONLY labels were provided
                    if lbl_map and not img_map:
                        sample_lbl = next(iter(lbl_map.values()))
                        grand = sample_lbl.parent.parent
                        if grand.is_dir():
                            for sib in sorted(grand.iterdir()):
                                if sib.is_dir() and any(tok in sib.name.lower() for tok in ("imagestr", "imagests", "imagesval", "images")):
                                    for c in _iter_dir_vols(sib):
                                        _reg(c, forced_role="image")
                                    if img_map:
                                        resolved_img_dir = str(sib.resolve())
                                        break

                    # Register session-only read-only preview roots for browsed masks
                    if allowed_lbl_roots:
                        with state.lock:
                            existing_r = {str(x.resolve()).lower() for x in state._browse_allowed_roots if x.exists()}
                            for r_dir in allowed_lbl_roots:
                                try:
                                    rr = r_dir.resolve()
                                    if str(rr).lower() not in existing_r:
                                        state._browse_allowed_roots.append(rr)
                                        existing_r.add(str(rr).lower())
                                except Exception:
                                    pass

                    cases_out: List[Dict[str, Any]] = []
                    paired_cnt = 0
                    for key in order_keys:
                        ip = img_map.get(key)
                        mp = lbl_map.get(key)
                        if ip is None and mp is None:
                            continue
                        primary = ip or mp
                        cid = _canonical_case_stem(primary, "image" if ip else "label")
                        try:
                            sz_mb = round(primary.stat().st_size / (1024 * 1024), 1)
                        except Exception:
                            sz_mb = 0.0
                        has_m = bool(mp and mp.is_file())
                        if has_m:
                            paired_cnt += 1
                        cases_out.append({
                            "id": cid,
                            "path": str(ip.resolve()) if ip else str(mp.resolve()),
                            "mask_path": str(mp.resolve()) if has_m else "",
                            "mask_dir": str(mp.parent.resolve()) if has_m else "",
                            "has_mask": has_m,
                            "has_image": bool(ip and ip.is_file()),
                            "modality_hint": "AUTO",
                            "size_mb": sz_mb,
                            "status": "existing" if has_m else "image_only",
                        })

                    self._send_json({
                        "ok": True,
                        "image_dir": resolved_img_dir,
                        "label_dir": resolved_lbl_dir,
                        "total": len(cases_out),
                        "paired_count": paired_cnt,
                        "cases": cases_out,
                    })
                    return

                if path == "/api/browse/clear":
                    with state.lock:
                        state._browse_allowed_roots = []
                    self._send_json({"ok": True})
                    return

                if path == "/api/palette/set":
                    req_pal = str(body.get("palette_id") or "").strip().lower()
                    raw_cust = body.get("custom_label_colors")
                    reset_cust = bool(body.get("reset_custom", False))
                    with state.lock:
                        if req_pal in PUBLICATION_PALETTES:
                            state.active_palette = req_pal
                        if reset_cust:
                            state.custom_label_colors = {}
                        elif isinstance(raw_cust, dict):
                            cleaned: Dict[str, str] = {}
                            for k, v in raw_cust.items():
                                norm_c = normalize_hex_color(v)
                                if norm_c and str(k).isdigit() and int(k) > 0:
                                    cleaned[str(int(k))] = norm_c
                            state.custom_label_colors = cleaned
                        state.view_generation += 1
                        out_pal = state.active_palette
                        out_cust = dict(state.custom_label_colors)
                    self._send_json({"ok": True, "active_palette": out_pal, "custom_label_colors": out_cust})
                    return

                if path == "/api/gallery/load-paths":
                    paths = body.get("paths") or []
                    if not isinstance(paths, list):
                        paths = [str(paths)]
                    res = state.gallery.ingest_paths(
                        paths=[str(x) for x in paths if str(x).strip()],
                        image_dir=str(body.get("image_dir") or "").strip(),
                        label_dir=str(body.get("label_dir") or "").strip(),
                        max_slots=int(body.get("max_slots") or 8),
                        append=bool(body.get("append", True)),
                        require_non_empty=bool(body.get("require_non_empty", False)),
                    )
                    self._send_json(res)
                    return

                if path == "/api/gallery/load-showcase":
                    res = state.gallery.load_lung_nodule_showcase(
                        limit=int(body.get("limit") or 8),
                        image_dir=str(body.get("image_dir") or os.environ.get("MEDSEG_SHOWCASE_IMAGE_DIR", "")).strip(),
                        label_dir=str(body.get("label_dir") or os.environ.get("MEDSEG_SHOWCASE_LABEL_DIR", "")).strip(),
                    )
                    self._send_json(res)
                    return

                if path == "/api/gallery/remove":
                    if body.get("clear_all"):
                        state.gallery.clear_all()
                        self._send_json({"ok": True, "slots": []})
                        return
                    sid = str(body.get("slot_id") or "").strip()
                    removed = state.gallery.remove_slot(sid)
                    self._send_json({"ok": True, "removed": removed, "slots": state.gallery.list_slots()})
                    return

                if path == "/api/mask/clear":
                    vgen = state.clear_mask()
                    self._send_json({"ok": True, "cleared": True, "view_gen": vgen})
                    return

                if path == "/api/viewer/clear":
                    if state.get_status_snapshot("job_status").get("state") == "running":
                        self._send_json({"error": "当前正在执行单病例分割，请等待完成或点击「取消」后再清空展示"}, 409)
                        return
                    vgen, ptok = state.clear_viewer()
                    self._send_json({"ok": True, "cleared": True, "view_gen": vgen, "preview_token": ptok})
                    return

                if path == "/api/mask/delete":
                    mp_raw = str(body.get("mask_path") or "").strip()
                    c_id = str(body.get("case_id") or "").strip()
                    batch_out_raw = str(body.get("batch_out_dir") or "").strip()
                    with state.lock:
                        cur_mask_p = state.current_mask_path
                    target_p = Path(mp_raw) if mp_raw else cur_mask_p
                    if target_p is None:
                        vgen = state.clear_mask()
                        self._send_json({"ok": True, "deleted_files": [], "delete_errors": [], "cleared": True, "view_gen": vgen, "message": "当前无已保存的标签文件，已清空视图标签"})
                        return
                    if not state.is_deletable_output_path(target_p):
                        self._send_json(
                            {"error": f"安全限制：仅允许删除 3D-MedSeg-Hub 在 outputs 输出目录内生成的标签（不可删除原始影像、非生成文件或内置示例）：{target_p}"},
                            403,
                        )
                        return

                    rp = Path(os.path.realpath(str(target_p)))
                    owned_targets: List[Path] = [rp]
                    seen_real: Set[str] = {str(rp).lower()}
                    delete_errors: List[str] = []

                    def _queue_owned(cand: Any, allow_json: bool = False) -> None:
                        if not cand:
                            return
                        cp = Path(str(cand))
                        if not state.is_deletable_output_path(cp, allow_index_json=allow_json):
                            return
                        cr = Path(os.path.realpath(str(cp)))
                        key = str(cr).lower()
                        if key not in seen_real:
                            seen_real.add(key)
                            owned_targets.append(cr)

                    # 1. Exact owned files recorded in sibling label_index.json (single case or per_case)
                    sib_idx = rp.parent / "label_index.json"
                    if sib_idx.is_file():
                        try:
                            jd = json.loads(sib_idx.read_text(encoding="utf-8"))
                            _queue_owned(jd.get("full_mask"))
                            _queue_owned(jd.get("nnunet_label"))
                            for cf in jd.get("classes") or []:
                                _queue_owned(cf.get("path"))
                            _queue_owned(sib_idx, allow_json=True)
                        except Exception as exc:
                            delete_errors.append(f"读取 label_index.json 失败: {exc}")

                    # 2. Single-case owned separate_labels/<task>/label_index.json entries (NO rmtree!)
                    if not c_id and (rp.parent / "separate_labels").is_dir():
                        for sub_idx in (rp.parent / "separate_labels").glob("*/label_index.json"):
                            if sub_idx.is_symlink():
                                continue
                            try:
                                jd = json.loads(sub_idx.read_text(encoding="utf-8"))
                                _queue_owned(jd.get("full_mask"))
                                for cf in jd.get("classes") or []:
                                    _queue_owned(cf.get("path"))
                                _queue_owned(sub_idx, allow_json=True)
                            except Exception as exc:
                                delete_errors.append(f"读取 {sub_idx.name} 失败: {exc}")

                    # 3. Exact manifest-owned batch artifacts for this exact case_id (NO prefix globs, NO rmtree!)
                    man_p_to_update: Optional[Path] = None
                    safe_cid_match = ""
                    if c_id:
                        from label_composer import _safe_case_id

                        safe_cid_match = _safe_case_id(c_id)
                        b_root = Path(batch_out_raw).resolve() if batch_out_raw else (Path(state.last_output_dir).resolve() if state.last_output_dir else None)
                        if b_root and b_root.is_dir():
                            _queue_owned(b_root / "labels" / f"{safe_cid_match}.nii.gz")
                            _queue_owned(b_root / f"{safe_cid_match}.nii.gz")
                            # Also queue any ledger-owned clean-mode by_class files for this exact case_id under b_root
                            for rec in state._read_ledger():
                                if str(rec.get("case_id", "")).lower() == safe_cid_match.lower() and rec.get("path"):
                                    rp_rec = Path(str(rec["path"]))
                                    if state._canonical_in_root(rp_rec, b_root):
                                        _queue_owned(rp_rec)
                            man_p = b_root / "batch_label_manifest.json"
                            if man_p.is_file() and not man_p.is_symlink():
                                man_p_to_update = man_p
                                try:
                                    md = json.loads(man_p.read_text(encoding="utf-8"))
                                    for c_entry in md.get("cases", []):
                                        if str(c_entry.get("case_id", "")).lower() != safe_cid_match.lower():
                                            continue
                                        _queue_owned(c_entry.get("full_mask"))
                                        _queue_owned(c_entry.get("nnunet_label"))
                                        _queue_owned(c_entry.get("index_path"), allow_json=True)
                                        for bf in c_entry.get("by_class_files") or []:
                                            _queue_owned(bf.get("path"))
                                        for cf in c_entry.get("classes") or []:
                                            _queue_owned(cf.get("path"))
                                except Exception as exc:
                                    delete_errors.append(f"解析 batch_label_manifest.json 失败: {exc}")

                    deleted: List[str] = []
                    for fp_del in owned_targets:
                        try:
                            fp_del.unlink(missing_ok=True)
                            deleted.append(str(fp_del))
                        except Exception as exc:
                            delete_errors.append(f"删除 {fp_del.name} 失败: {exc}")

                    if man_p_to_update is not None and safe_cid_match:
                        try:
                            md = json.loads(man_p_to_update.read_text(encoding="utf-8"))
                            md["cases"] = [c for c in md.get("cases", []) if str(c.get("case_id", "")).lower() != safe_cid_match.lower()]
                            md["case_count"] = len({c.get("case_id") for c in md["cases"]})
                            md["entry_count"] = len(md["cases"])
                            for cls_bucket in (md.get("by_class") or {}).values():
                                if isinstance(cls_bucket, dict) and isinstance(cls_bucket.get("files"), list):
                                    cls_bucket["files"] = [
                                        f for f in cls_bucket["files"]
                                        if str(f.get("case_id", "")).lower() != safe_cid_match.lower()
                                    ]
                                    cls_bucket["count"] = len(cls_bucket["files"])
                            man_p_to_update.write_text(json.dumps(md, ensure_ascii=False, indent=2), encoding="utf-8")
                        except Exception as exc:
                            delete_errors.append(f"更新 batch_label_manifest.json 失败: {exc}")

                    deleted_lower = {os.path.realpath(d).lower() for d in deleted}
                    state.prune_generated_ledger(set(deleted))
                    cleared_active = False
                    vgen = state.view_generation
                    with state.lock:
                        for k in list(state._mask_cache.keys()):
                            if k and os.path.realpath(str(k[0])).lower() in deleted_lower:
                                state._mask_cache.pop(k, None)
                        cur_real = os.path.realpath(str(state.current_mask_path)).lower() if state.current_mask_path else ""
                        if cur_real and cur_real in deleted_lower and not Path(cur_real).exists():
                            cleared_active = True
                    if cleared_active:
                        vgen = state.clear_mask()
                    self._send_json({
                        "ok": len(deleted) > 0 and not delete_errors,
                        "partial": len(deleted) > 0 and bool(delete_errors),
                        "deleted_files": deleted,
                        "delete_errors": delete_errors,
                        "cleared": cleared_active,
                        "view_gen": vgen,
                    })
                    return

                if path == "/api/export/meshes":
                    if state.current_mask_path is None:
                        self._send_json({"error": "当前无分割掩膜"}, 400)
                        return
                    out_dir = Path(state.last_output_dir) if state.last_output_dir else (state.outputs_root / "exports")
                    sel = body.get("selected_labels")
                    mm = export_mask_to_meshes(state.current_mask_path, out_dir, label_map=state.label_map, selected_labels=sel)
                    state.last_mesh_dir = mm["mesh_dir"]
                    state.last_blender_script = mm.get("blender_script")
                    self._send_json({"ok": True, **mm})
                    return

                if path == "/api/export/transparent-png":
                    if state.current_mask_path is None:
                        self._send_json({"error": "当前无分割掩膜"}, 400)
                        return
                    out_dir = (Path(state.last_output_dir) if state.last_output_dir else (state.outputs_root / "exports")) / "transparent_overlays"
                    sel = set(int(x) for x in body["selected_labels"]) if body.get("selected_labels") else None
                    res = export_transparent_overlay_pngs(state.current_mask_path, out_dir, visible_labels=sel)
                    state.last_transparent_dir = res["out_dir"]
                    self._send_json({"ok": True, **res})
                    return

                if path == "/api/export/render-3d":
                    if not state.vtk_renderer.is_available():
                        self._send_json({"error": "当前环境未安装 PyVista/VTK 离线三维渲染引擎"}, 503)
                        return
                    with state.lock:
                        mask_p = state.current_mask_path
                        lm_snap = dict(state.label_map)
                        base_out = Path(state.last_output_dir) if state.last_output_dir else (state.outputs_root / "exports")
                        pal_snap = state.active_palette
                        cust_snap = dict(state.custom_label_colors)
                    if mask_p is None:
                        self._send_json({"error": "当前无分割掩膜"}, 400)
                        return
                    out_dir = base_out / "renders_3d"
                    sel = set(int(x) for x in body["selected_labels"]) if body.get("selected_labels") else None
                    saved = state.vtk_renderer.export_offline_renders(
                        mask_p,
                        lm_snap,
                        out_dir,
                        visible_labels=sel,
                        size=1080,
                        preset="cinematic",
                        palette_id=pal_snap,
                        custom_colors=cust_snap,
                    )
                    self._send_json({"ok": True, "out_dir": str(out_dir), "files": saved})
                    return

                if path == "/api/export/separate-labels":
                    if state.current_mask_path is None:
                        self._send_json({"error": "当前无分割掩膜"}, 400)
                        return
                    out_dir = (Path(state.last_output_dir) if state.last_output_dir else (state.outputs_root / "exports")) / "separate_labels"
                    sel = [int(x) for x in body["selected_labels"]] if body.get("selected_labels") else None
                    tag = str(body.get("task_tag") or "by_class")
                    nstyle = str(body.get("naming_style") or "nnunet").lower()
                    case_id_exp = derive_nnunet_case_id(state.current_input_path or state.current_mask_path)
                    res = export_separate_class_masks(
                        state.current_mask_path,
                        out_dir,
                        label_map=state.label_map,
                        task_tag=tag,
                        selected_labels=sel,
                        deidentify=True,
                        naming_style=nstyle,
                        case_prefix=case_id_exp,
                    )
                    self._send_json({"ok": True, **res})
                    return

                if path == "/api/models/download-all":
                    with state.lock:
                        if state.upgrade_in_progress:
                            self._send_json({"error": "正在执行软件升级，请等待升级完成后再下载模型"}, 409)
                            return
                        if state.dl_all_status.get("state") == "running":
                            self._send_json({"ok": True, "state": "running", "message": "全量下载任务已在运行"})
                            return
                        state.dl_all_cancel = False
                        state.dl_all_status = {
                            "state": "running", "progress": 2, "done": 0, "total": 0,
                            "skipped": 0, "failed": 0, "current": "", "message": "正在检查本地权重状态...",
                        }
                    mirror = str(body.get("mirror_prefix") or state.app_config.get("mirror_prefix") or "").strip()

                    def _bg_dl_all() -> None:
                        try:
                            reg = state.weight_manager.load_registry()
                            todo = []
                            skipped = 0
                            for m in reg.get("models", []):
                                if is_forbidden_model(m):
                                    continue
                                eng = state.engines.get(m["engine"])
                                if not eng:
                                    continue
                                if eng.check_model_installed(m):
                                    skipped += 1
                                    continue
                                if m.get("download_mode") == "totalseg_builtin" or m.get("download_url"):
                                    todo.append(m)
                            todo.sort(key=lambda m: (0 if m["id"] in ("ts_total_mr", "ts_total_mr_fast") else (1 if m.get("modality") == "MR" else (2 if m.get("modality") == "US" else 3))))
                            total = len(todo)
                            done = 0
                            failed: List[str] = []
                            state.set_status("dl_all_status", {
                                "state": "running", "progress": 2, "done": 0, "total": total,
                                "skipped": skipped, "failed": 0, "current": "",
                                "message": f"准备下载 {total} 项缺失公开权重（已就绪 {skipped} 项跳过）..." if total else f"全部 {skipped} 项可下载公开权重均已就绪！",
                            })
                            for idx, m in enumerate(todo, start=1):
                                if state.dl_all_cancel:
                                    break
                                mid = m["id"]
                                state.update_status(
                                    "dl_all_status",
                                    current=mid,
                                    progress=int(96 * (idx - 1) / max(1, total)),
                                    message=f"[{idx}/{total}] 正在下载配置 {m.get('name', mid)}...",
                                )
                                try:
                                    state.weight_manager.download_model(
                                        mid,
                                        mirror_prefix=mirror,
                                        progress_cb=lambda p, msg, _i=idx, _t=total, _n=mid: state.update_status(
                                            "dl_all_status",
                                            progress=min(99, int((_i - 1 + p / 100.0) * 100.0 / max(1, _t))),
                                            message=f"[{_i}/{_t}] {_n}: {msg}",
                                        ),
                                        cancel_check=lambda: bool(state.dl_all_cancel),
                                    )
                                    done += 1
                                except DownloadCancelledError:
                                    break
                                except Exception as exc:
                                    failed.append(f"{mid}: {exc}")
                            final_st = "cancelled" if state.dl_all_cancel else "completed"
                            cur_prog = state.get_status_snapshot("dl_all_status").get("progress", 0)
                            state.set_status("dl_all_status", {
                                "state": final_st,
                                "progress": 100 if final_st == "completed" else cur_prog,
                                "done": done, "total": total, "skipped": skipped,
                                "failed": len(failed), "failed_items": failed, "current": "",
                                "message": (
                                    f"已取消（本次完成 {done}/{total}，跳过已就绪 {skipped}，失败 {len(failed)}）"
                                    if final_st == "cancelled"
                                    else f"一键更新完成！本次配置 {done}/{total} 项 · 已有 {skipped} 项 · 失败 {len(failed)} 项"
                                ),
                            })
                        except Exception as exc:
                            state.set_status("dl_all_status", {"state": "failed", "progress": 0, "done": 0, "total": 0, "skipped": 0, "failed": 1, "current": "", "message": str(exc)})

                    threading.Thread(target=_bg_dl_all, daemon=True).start()
                    self._send_json({"ok": True, "state": "running"})
                    return

                if path == "/api/models/download-all/cancel":
                    state.dl_all_cancel = True
                    self._send_json({"ok": True})
                    return

                if path == "/api/models/download/cancel":
                    state.dl_cancel = True
                    self._send_json({"ok": True})
                    return

                if path == "/api/models/download":
                    mid = str(body.get("model_id", "")).strip()
                    if not mid:
                        self._send_json({"error": "缺少 model_id"}, 400)
                        return
                    try:
                        entry = state.weight_manager.get_model_entry(mid)
                    except KeyError:
                        self._send_json({"error": f"未找到模型 ID: {mid}"}, 404)
                        return
                    if is_forbidden_model(entry):
                        self._send_json({"error": f"模型 {mid} 属于未公开排除数据集，禁止下载"}, 403)
                        return
                    if entry.get("download_mode") != "totalseg_builtin" and not entry.get("download_url"):
                        self._send_json({"error": f"模型 {entry.get('name', mid)} 暂无官方直连权重包（社区槽位），请点击「离线导入 .segpkg/.zip」"}, 422)
                        return

                    mirror = str(body.get("mirror_prefix") or state.app_config.get("mirror_prefix") or "").strip()
                    with state.lock:
                        if state.upgrade_in_progress:
                            self._send_json({"error": "正在执行软件升级，请等待升级完成后再下载模型"}, 409)
                            return
                        if state.dl_status.get("state") == "running":
                            self._send_json({"error": f"已有权重正在下载中（{state.dl_status.get('model_id')}），请稍候或先取消"}, 409)
                            return
                        job_id = uuid.uuid4().hex[:10]
                        state.dl_cancel = False
                        state.dl_status = {
                            "state": "running", "job_id": job_id, "model_id": mid,
                            "model_name": entry.get("name", mid), "progress": 5,
                            "message": f"正在准备下载 {entry.get('name', mid)}...",
                        }

                    def _bg_dl(_jid: str = job_id, _mid: str = mid, _name: str = str(entry.get("name", mid))) -> None:
                        try:
                            out_d = state.weight_manager.download_model(
                                _mid,
                                mirror_prefix=mirror,
                                progress_cb=lambda p, m: state.update_status("dl_status", progress=int(p), message=str(m)),
                                cancel_check=lambda: bool(state.dl_cancel),
                            )
                            state.set_status("dl_status", {"state": "completed", "job_id": _jid, "model_id": _mid, "model_name": _name, "progress": 100, "message": f"安装完成: {out_d}"})
                        except DownloadCancelledError:
                            state.set_status("dl_status", {"state": "cancelled", "job_id": _jid, "model_id": _mid, "model_name": _name, "progress": 0, "message": f"已取消下载 {_name}"})
                        except Exception as exc:
                            state.set_status("dl_status", {"state": "failed", "job_id": _jid, "model_id": _mid, "model_name": _name, "progress": 0, "message": str(exc)})

                    threading.Thread(target=_bg_dl, daemon=True).start()
                    self._send_json({"ok": True, "state": "running", "job_id": job_id, "model_id": mid})
                    return

                if path == "/api/models/import-offline":
                    zp = Path(str(body.get("zip_path", "")))
                    eng = body.get("engine") or None
                    res = state.weight_manager.import_offline_package(zp, eng)
                    self._send_json({"ok": True, **res})
                    return

                if path == "/api/models/sync":
                    try:
                        data = state.weight_manager.sync_from_github()
                    except SyncConfigError as exc:
                        self._send_json({"error": str(exc)}, 422)
                        return
                    self._send_json({"ok": True, "count": len(data.get("models", []))})
                    return

                if path == "/api/settings/save":
                    for url_k in ("registry_url", "mirror_prefix"):
                        if url_k in body:
                            u_val = str(body[url_k] or "").strip()
                            if u_val and not (u_val.startswith("https://") or u_val.startswith("http://")):
                                self._send_json({"error": f"{url_k} 必须以 https:// 或 http:// 开头"}, 400)
                                return
                            body[url_k] = u_val
                    for k in ("execution_mode", "github_owner", "github_repo", "registry_url", "mirror_prefix"):
                        if k in body:
                            state.app_config[k] = body[k]
                    if isinstance(body.get("docker"), dict):
                        state.app_config.setdefault("docker", {}).update(body["docker"])
                    state.config_path.write_text(json.dumps(state.app_config, ensure_ascii=False, indent=2), encoding="utf-8")
                    self._send_json({"ok": True, "config": state.app_config})
                    return

                if path == "/api/docker/pull":
                    from docker_runner import pull_engine_image

                    eid = str(body.get("engine_id", "totalsegmentator"))
                    img = pull_engine_image(eid, state.app_config)
                    self._send_json({"ok": True, "image": img})
                    return

                if path == "/api/docker/build":
                    from docker_runner import build_engine_image

                    eid = str(body.get("engine_id", "totalsegmentator"))
                    img = build_engine_image(eid, state.project_root, state.app_config)
                    self._send_json({"ok": True, "image": img})
                    return

                if path == "/api/shortcut/sync":
                    from sync_shortcut import sync_desktop_shortcut

                    mode = str(body.get("mode", "standalone_exe"))
                    name = str((state.app_config.get("launcher") or {}).get("shortcut_name", "3D MedSeg Hub"))
                    res = sync_desktop_shortcut(state.project_root, mode=mode, shortcut_name=name)
                    state.app_config.setdefault("launcher", {})["selected_mode"] = mode
                    state._meta_cache.pop("shortcut", None)
                    self._send_json({"ok": True, **res})
                    return

                if path == "/api/shortcut/remove":
                    from sync_shortcut import remove_desktop_shortcut

                    name = str((state.app_config.get("launcher") or {}).get("shortcut_name", "3D MedSeg Hub"))
                    res = remove_desktop_shortcut(shortcut_name=name)
                    self._send_json({"ok": True, **res})
                    return

                if path == "/api/app-update/check":
                    force = bool(body.get("force", False))
                    upd = state.app_updater.check_for_updates(force=force)
                    self._send_json({"ok": True, "update": upd})
                    return

                if path == "/api/app-update/download":
                    try:
                        upd = state.app_updater.start_download()
                        self._send_json({"ok": True, "update": upd})
                    except Exception as exc:
                        self._send_json({"error": str(exc)}, 400)
                    return

                if path == "/api/app-update/cancel":
                    upd = state.app_updater.cancel_download()
                    self._send_json({"ok": True, "update": upd})
                    return

                if path == "/api/app-update/apply":
                    with state.lock:
                        if state.upgrade_in_progress:
                            self._send_json({"error": "软件升级已在执行中，请稍候。"}, 409)
                            return
                        if state.job_status.get("state") == "running":
                            self._send_json({"error": "当前正在执行单病例分割任务，请等待完成或取消后再升级软件。"}, 409)
                            return
                        if state.batch_status.get("state") == "running":
                            self._send_json({"error": "当前正在执行批量分割队列，请等待完成或取消后再升级软件。"}, 409)
                            return
                        if state.dl_status.get("state") == "running" or state.dl_all_status.get("state") == "running":
                            self._send_json({"error": "当前正在下载公开模型权重，请等待下载完成后再升级软件。"}, 409)
                            return
                        state.upgrade_in_progress = True
                        state.upgrade_launched = False
                        state.upgrade_exited = False
                        state.upgrade_attempt_id += 1
                        my_attempt_id = state.upgrade_attempt_id

                    def _clear_upgrade_flag(aid: int = my_attempt_id) -> None:
                        with state.lock:
                            if state.upgrade_attempt_id == aid:
                                state.upgrade_exited = True
                                if not state.shutdown_for_upgrade:
                                    state.upgrade_in_progress = False
                                    state.upgrade_launched = False

                    launched_for_quit = False
                    try:
                        res = state.app_updater.apply_update(on_installer_exit=_clear_upgrade_flag)
                        launched_for_quit = bool(res.get("should_quit"))
                        if launched_for_quit:
                            with state.lock:
                                if state.upgrade_attempt_id == my_attempt_id and state.upgrade_in_progress:
                                    state.upgrade_launched = True
                            res["upgrade_attempt_id"] = my_attempt_id
                        self._send_json(res)
                    except Exception as exc:
                        self._send_json({"error": str(exc)}, 400)
                    finally:
                        if not launched_for_quit:
                            _clear_upgrade_flag()
                    return

                if path == "/api/cases/load":
                    cid = str(body.get("case_id", ""))
                    c = state.case_store.get_case(cid)
                    if not c:
                        self._send_json({"error": "病例不存在"}, 404)
                        return
                    wi = c.get("working_input") or c.get("input_path")
                    img_res = state.load_image(Path(wi)) if wi and Path(wi).exists() else None
                    msk_res = state.load_mask(Path(c["primary_mask_path"])) if c.get("primary_mask_path") and Path(c["primary_mask_path"]).exists() else None
                    jpath = Path(c.get("output_dir") or "") / "segmentation_statistics.json"
                    stats, bio = [], {}
                    if jpath.exists():
                        jd = json.loads(jpath.read_text(encoding="utf-8"))
                        stats = jd.get("structures") or []
                        bio = jd.get("biomarkers") or {}
                    self._send_json({"ok": True, "case": c, "image": img_res, "mask": msk_res, "stats": stats, "biomarkers": bio})
                    return

                if path == "/api/cases/delete":
                    ok = state.case_store.delete_case(str(body.get("case_id", "")))
                    self._send_json({"ok": ok})
                    return

                if path == "/api/export/cohort":
                    out_p = Path(str(body.get("out_path") or (state.outputs_root / "cohort_summary.xlsx")))
                    p = state.case_store.export_cohort_excel(None, out_p)
                    self._send_json({"ok": True, "path": str(p)})
                    return

                self._send_json({"error": f"Unknown POST endpoint: {path}"}, 404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)

    return Handler


class LocalWorkstationServer:
    """Starts the embedded ThreadingHTTPServer on 127.0.0.1:0 in a daemon thread."""

    def __init__(self, project_root: Path, mode_override: Optional[str] = None):
        self.state = HubState(project_root, mode_override=mode_override)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        self.port = int(self.server.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}/"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> str:
        self._thread.start()
        return self.url

    def stop(self) -> None:
        try:
            self.server.shutdown()
            self.server.server_close()
        except Exception:
            pass
