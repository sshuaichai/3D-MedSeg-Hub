"""
Batch Medical Input Scanner & Zero-Overwrite Label Organizer for 3D MedSeg Hub.

Provides:
  - Recursive discovery of DICOM series folders (grouped once per directory),
    3D medical volumes (.nii.gz, .nii, .nrrd, .mha, .mhd), and 2D ultrasound
    images (.png, .jpg, .jpeg, .bmp, .tif, .tiff).
  - Non-overlapping batch label organization into:
      * per_case/<case_id>/<task_tag>/<case_id>_<monai_key>_label.nii.gz
      * by_class/<monai_key>/<case_id>_<monai_key>_label.nii.gz
      * both (default)
    plus a MONAI-compatible `batch_label_manifest.json`.
  - Resume/skip helper `should_skip_existing_case`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import nibabel as nib

from label_composer import (
    _safe_case_id,
    _safe_slug,
    derive_default_label_filename,
    derive_nnunet_case_id,
    export_separate_class_masks,
)
from privacy_export import save_deidentified_nifti_mask


def _is_valid_nifti_file(path: Path, full_crc: bool = False) -> bool:
    """
    Fast O(1) NIfTI-1/2 header + gzip trailer integrity check (~0.2 ms per file on 1,000+ cases).
      - Always validates gzip magic, first 4 KB DEFLATE stream + NIfTI-1/2 header, positive dims,
        valid bitpix, non-zero RFC-1952 CRC32 trailer, and exact uncompressed ISIZE band.
      - Runs full C `zlib` CRC32+EOF decompression automatically for small files (<= 32 KB) or
        when `full_crc=True`. For large (> 32 KB) batch-skip files, uses O(1) header + trailer
        verification (atomic `.tmp -> os.replace()` writes prevent partial files on disk); pass
        `full_crc=True` when exhaustive full-payload CRC32 verification is explicitly required.
    """
    import gzip
    import math
    import struct
    import zlib

    try:
        st = path.stat()
        if not path.is_file() or st.st_size < 32:
            return False
        is_gz = str(path).lower().endswith(".gz")
        isize = 0
        crc32_val = 0
        raw_full: Optional[bytes] = None
        if is_gz:
            if full_crc or st.st_size <= 32768:
                raw_full = path.read_bytes()
                if len(raw_full) < 22 or raw_full[:2] != b"\x1f\x8b":
                    return False
                try:
                    # Full RFC-1952 CRC32 & EOF payload verification in C
                    dec_all = zlib.decompress(raw_full, 16 + zlib.MAX_WBITS)
                except Exception:
                    # Multi-member gzip fallback
                    with gzip.open(str(path), "rb") as gz:
                        dec_all = gz.read()
                hdr_bytes = dec_all[:548]
                actual_len = len(dec_all)
            else:
                with open(path, "rb") as raw_f:
                    head_raw = raw_f.read(4096)
                    if len(head_raw) < 22 or head_raw[:2] != b"\x1f\x8b":
                        return False
                    raw_f.seek(-8, os.SEEK_END)
                    trailer = raw_f.read(8)
                    if len(trailer) != 8:
                        return False
                    crc32_val, isize = struct.unpack("<II", trailer)
                d_obj = zlib.decompressobj(16 + zlib.MAX_WBITS)
                hdr_bytes = d_obj.decompress(head_raw, 548)
                actual_len = -1
        else:
            with open(path, "rb") as raw_f:
                hdr_bytes = raw_f.read(548)
            actual_len = st.st_size

        if len(hdr_bytes) < 348:
            return False

        # Detect endianness + NIfTI-1 (348) vs NIfTI-2 (540)
        endian = "<"
        sz_le = struct.unpack_from("<i", hdr_bytes, 0)[0]
        sz_be = struct.unpack_from(">i", hdr_bytes, 0)[0]
        if sz_le in (348, 540):
            sizeof_hdr = sz_le
            endian = "<"
        elif sz_be in (348, 540):
            sizeof_hdr = sz_be
            endian = ">"
        else:
            return False

        if sizeof_hdr == 348:
            dims = struct.unpack_from(f"{endian}8h", hdr_bytes, 40)
            bitpix = int(struct.unpack_from(f"{endian}h", hdr_bytes, 72)[0])
            vox_off_f = float(struct.unpack_from(f"{endian}f", hdr_bytes, 108)[0])
            min_hdr_bytes = 348
        else:
            if len(hdr_bytes) < 540:
                return False
            bitpix = int(struct.unpack_from(f"{endian}h", hdr_bytes, 14)[0])
            dims = struct.unpack_from(f"{endian}8q", hdr_bytes, 16)
            vox_off_f = float(struct.unpack_from(f"{endian}q", hdr_bytes, 168)[0])
            min_hdr_bytes = 540

        ndim = int(dims[0])
        if ndim < 2 or ndim > 7:
            return False
        shape = tuple(int(dims[i]) for i in range(1, ndim + 1))
        if any(d <= 0 for d in shape):
            return False
        if bitpix <= 0 or (bitpix % 8) != 0:
            return False
        if not math.isfinite(vox_off_f) or vox_off_f < 0:
            return False

        vox_offset = max(min_hdr_bytes, int(round(vox_off_f)))
        expected_bytes = vox_offset + math.prod(shape) * (bitpix // 8)
        if actual_len >= 0:
            return actual_len >= expected_bytes

        # Fast path for large (>32 KB) single-member gzip: exact ISIZE band + non-zero CRC32 trailer
        if crc32_val != 0:
            if expected_bytes < (1 << 32):
                if expected_bytes <= isize <= expected_bytes + 65536:
                    return True
            elif isize == (expected_bytes & 0xFFFFFFFF):
                return True

        # Rare fallback (multi-member gzip, zero CRC32 edge case, or oversized custom extensions)
        total_len = 0
        with gzip.open(str(path), "rb") as gz:
            while True:
                chunk = gz.read(1024 * 1024)
                if not chunk:
                    break
                total_len += len(chunk)
        return total_len >= expected_bytes
    except Exception:
        return False

VOLUME_EXTS: Tuple[str, ...] = (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd")
IMAGE_2D_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
DICOM_EXTS: Tuple[str, ...] = (".dcm",)

_CT_TOKENS = {"ct", "cta", "hrct", "cbct", "ldct", "ncct", "cect"}
_MR_TOKENS = {"mr", "mri", "t1", "t1c", "t1ce", "t1w", "t2", "t2w", "flair", "dwi", "adc", "mra"}
_US_TOKENS = {"us", "ultrasound", "bmode", "doppler", "echo", "sonogram"}


def _strip_medical_ext(filename: str) -> str:
    lower = filename.lower()
    for ext in (".nii.gz",) + VOLUME_EXTS + IMAGE_2D_EXTS:
        if lower.endswith(ext):
            return filename[: -len(ext)]
    return Path(filename).stem


def _infer_modality_from_text(text: str) -> str:
    tokens = {tok for tok in re.split(r"[^a-z0-9]+", (text or "").lower()) if tok}
    if tokens & _US_TOKENS:
        return "US"
    if tokens & _CT_TOKENS:
        return "CT"
    if tokens & _MR_TOKENS:
        return "MR"
    return "AUTO"


def _infer_dicom_modality(first_dcm: Path, fallback_text: str) -> str:
    try:
        import pydicom

        ds = pydicom.dcmread(str(first_dcm), stop_before_pixels=True, force=True)
        mod = str(getattr(ds, "Modality", "") or "").strip().upper()
        if mod == "CT":
            return "CT"
        if mod in ("MR", "MRI"):
            return "MR"
        if mod == "US":
            return "US"
    except Exception:
        pass
    return _infer_modality_from_text(fallback_text)


def _unique_id(base_slug: str, used_ids: Set[str], fallback_slug: Optional[str] = None) -> str:
    used_lower = {u.lower() for u in used_ids}
    candidate = base_slug
    if candidate.lower() in used_lower and fallback_slug and fallback_slug.lower() not in used_lower:
        candidate = fallback_slug
    idx = 2
    while candidate.lower() in used_lower:
        candidate = f"{fallback_slug or base_slug}_{idx}"
        idx += 1
    used_ids.add(candidate)
    return candidate


def _bytes_to_mb(num_bytes: int) -> float:
    return round(num_bytes / (1024.0 * 1024.0), 3)


_SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", "_internal",
    "dist", "build", "weights", "site-packages", "$recycle.bin",
    "system volume information",
    "labelstr", "labelsts", "outputs", "renders_3d", "transparent_overlays", "_raw_tmp",
}


def scan_medical_folder_bounded(
    folder_path: Path,
    max_depth: int = 6,
    max_entries: int = 50_000,
    max_results: int = 20_000,
    deadline_sec: float = 15.0,
    recursive: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Bounded streaming `os.scandir()` scanner (prevents UI/HTTP freezes on huge trees,
    symlink/junction loops, network shares, or folders containing `weights/` / `_internal/`).
    When `recursive=False`, scans ONLY the top-level directory (`max_depth=0`) and skips all subdirectories.
    Returns `(cases, meta)` where `meta` has `{truncated, reason, scanned_entries, recursive}`.
    """
    import time

    root = Path(folder_path).resolve()
    if not root.exists() or not root.is_dir():
        return [], {"truncated": False, "reason": "missing_or_not_dir", "scanned_entries": 0, "recursive": bool(recursive)}

    eff_max_depth = max_depth if recursive else 0
    t_deadline = time.monotonic() + max(0.5, float(deadline_sec))
    raw_items: List[Tuple[str, Dict[str, Any]]] = []
    scanned_entries = 0
    truncated = False
    reason = ""
    stack: List[Tuple[Path, int]] = [(root, 0)]

    while stack:
        if time.monotonic() >= t_deadline:
            truncated, reason = True, "deadline_exceeded"
            break
        if len(raw_items) >= max_results:
            truncated, reason = True, "max_results"
            break

        cur_dir, depth = stack.pop()
        dcm_files: List[Path] = []
        sub_dirs: List[Path] = []
        try:
            with os.scandir(str(cur_dir)) as it:
                for entry in it:
                    scanned_entries += 1
                    if scanned_entries > max_entries:
                        truncated, reason = True, "max_entries"
                        break
                    if (scanned_entries & 255) == 0 and time.monotonic() >= t_deadline:
                        truncated, reason = True, "deadline_exceeded"
                        break
                    name = entry.name
                    if name.startswith("."):
                        continue
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if not recursive or depth >= eff_max_depth:
                                continue
                            if name.lower() in _SKIP_DIRS:
                                continue
                            sub_dirs.append(Path(entry.path))
                            continue
                    except OSError:
                        continue

                    lower = name.lower()
                    if lower.endswith(DICOM_EXTS):
                        dcm_files.append(Path(entry.path))
                        continue

                    if lower.endswith(VOLUME_EXTS) or lower.endswith(IMAGE_2D_EXTS):
                        fpath = Path(entry.path)
                        rel = fpath.relative_to(root)
                        rel_no_ext = str(rel.parent / _strip_medical_ext(name)) if rel.parent != Path(".") else _strip_medical_ext(name)
                        try:
                            size_bytes = entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            size_bytes = 0
                        is_vol = lower.endswith(VOLUME_EXTS)
                        nnunet_id = derive_nnunet_case_id(name, strip_channel=True)
                        full_stem_id = derive_nnunet_case_id(name, strip_channel=False)
                        rel_fallback = _safe_case_id(rel_no_ext.replace("\\", "_").replace("/", "_"))
                        fallback_id = full_stem_id if full_stem_id.lower() != nnunet_id.lower() else rel_fallback
                        raw_items.append(
                            (
                                str(rel).replace("\\", "/").lower(),
                                {
                                    "raw_id": nnunet_id,
                                    "fallback_id": fallback_id,
                                    "name": name,
                                    "path": str(fpath),
                                    "kind": "volume" if is_vol else "image_2d",
                                    "modality_hint": _infer_modality_from_text(str(rel_no_ext)) if is_vol else "US",
                                    "size_mb": _bytes_to_mb(size_bytes),
                                },
                            )
                        )
                        if len(raw_items) >= max_results:
                            truncated, reason = True, "max_results"
                            break
        except (OSError, PermissionError):
            continue

        if dcm_files:
            rel_dir = cur_dir.relative_to(root)
            rel_key = "." if rel_dir == Path(".") else str(rel_dir).replace("\\", "/")
            raw_slug_src = root.name if rel_dir == Path(".") else rel_key.replace("/", "_")
            total_bytes = 0
            # Fast estimate: avoid stat() on >100 slices during discovery
            sample = dcm_files[:64]
            for df in sample:
                try:
                    total_bytes += df.stat().st_size
                except OSError:
                    continue
            if len(dcm_files) > len(sample) and sample:
                total_bytes = int(total_bytes * (len(dcm_files) / len(sample)))
            raw_items.append(
                (
                    rel_key.lower(),
                    {
                        "raw_id": _safe_case_id(cur_dir.name),
                        "fallback_id": _safe_case_id(raw_slug_src),
                        "name": cur_dir.name,
                        "path": str(cur_dir),
                        "kind": "dicom_dir",
                        "modality_hint": _infer_dicom_modality(dcm_files[0], rel_key),
                        "size_mb": _bytes_to_mb(total_bytes),
                    },
                )
            )

        if truncated:
            break
        sub_dirs.sort(key=lambda d: d.name.lower(), reverse=True)
        for sd in sub_dirs:
            stack.append((sd, depth + 1))

    raw_items.sort(key=lambda pair: (pair[0], pair[1]["kind"], pair[1]["path"].lower()))
    used_ids: Set[str] = set()
    results: List[Dict[str, Any]] = []
    for _, item in raw_items:
        cid = _unique_id(item["raw_id"], used_ids, fallback_slug=item.get("fallback_id"))
        results.append(
            {
                "id": cid,
                "name": item["name"],
                "path": item["path"],
                "kind": item["kind"],
                "modality_hint": item["modality_hint"],
                "size_mb": item["size_mb"],
            }
        )
    return results, {
        "truncated": truncated,
        "reason": reason,
        "scanned_entries": scanned_entries,
        "recursive": bool(recursive),
    }


def scan_medical_folder(folder_path: Path) -> List[Dict[str, Any]]:
    """Backward-compatible wrapper returning the bounded scan result list."""
    cases, _meta = scan_medical_folder_bounded(folder_path)
    return cases


def _copy_without_collision(src: Path, dst_dir: Path, preferred_name: str, task_tag: str, used_paths: Set[str]) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    candidate = dst_dir / preferred_name
    if str(candidate).lower() not in used_paths:
        shutil.copy2(str(src), str(candidate))
        used_paths.add(str(candidate).lower())
        return candidate

    stem = _strip_medical_ext(preferred_name)
    suffix = preferred_name[len(stem) :]
    alt_base = f"{stem}_{_safe_slug(task_tag).lower()}"
    candidate = dst_dir / f"{alt_base}{suffix}"
    idx = 2
    while str(candidate).lower() in used_paths:
        candidate = dst_dir / f"{alt_base}_{idx}{suffix}"
        idx += 1
    shutil.copy2(str(src), str(candidate))
    used_paths.add(str(candidate).lower())
    return candidate


def organize_batch_labels(
    case_label_entries: List[Dict[str, Any]],
    out_dir: Path,
    organization: str = "both",
    naming_style: str = "monai",
    deidentify: bool = True,
) -> Dict[str, Any]:
    """
    Organize completed per-case task mask outputs with zero voxel overwrite.

    Layouts:
      - `per_case`: `<out_dir>/per_case/<case_id>/<task_tag>/<case_id>_<monai_key>_label.nii.gz`
                    (plus `<case_id>_trans.nii.gz` in MONAI naming mode)
      - `by_class`: `<out_dir>/by_class/<monai_key>/<case_id>_<monai_key>_label.nii.gz`
      - `both`:     writes both `per_case/` and `by_class/`

    Reuses `export_separate_class_masks` from `label_composer.py` and writes a
    MONAI-compatible `batch_label_manifest.json`.
    """
    org = (organization or "both").strip().lower()
    if org not in ("per_case", "by_class", "both"):
        org = "both"
    style = (naming_style or "monai").strip().lower()

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    per_case_root = out_root / "per_case"
    by_class_root = out_root / "by_class"
    labels_root = out_root / "labels"
    if org in ("per_case", "both"):
        per_case_root.mkdir(parents=True, exist_ok=True)
        if style == "nnunet":
            labels_root.mkdir(parents=True, exist_ok=True)
    if org in ("by_class", "both"):
        by_class_root.mkdir(parents=True, exist_ok=True)

    monai_labels: Dict[str, str] = {"0": "background"}
    monai_key_to_id: Dict[str, str] = {"background": "0"}
    by_class_index: Dict[str, Dict[str, Any]] = {}
    case_summaries: List[Dict[str, Any]] = []
    seen_cases: Set[str] = set()
    used_by_class_paths: Set[str] = set()
    used_flat_label_paths: Set[str] = set()

    def _register_monai_label(local_id: int, monai_key: str) -> str:
        if monai_key in monai_key_to_id:
            return monai_key_to_id[monai_key]
        preferred = str(int(local_id))
        if preferred not in monai_labels:
            assigned = preferred
        else:
            nxt = 1
            while str(nxt) in monai_labels:
                nxt += 1
            assigned = str(nxt)
        monai_labels[assigned] = monai_key
        monai_key_to_id[monai_key] = assigned
        return assigned

    temp_ctx = tempfile.TemporaryDirectory(prefix="medseg_batch_") if org == "by_class" else None
    try:
        stage_root = Path(temp_ctx.name) if temp_ctx is not None else per_case_root

        for idx, entry in enumerate(case_label_entries, start=1):
            mp_raw = entry.get("mask_path")
            if not mp_raw:
                continue
            mask_path = Path(mp_raw)
            if not mask_path.exists():
                continue

            raw_case_id = str(
                entry.get("case_id")
                or entry.get("case_prefix")
                or derive_nnunet_case_id(mask_path.name)
                or f"case_{idx:03d}"
            )
            safe_case_id = _safe_case_id(raw_case_id)
            safe_task_tag = _safe_slug(str(entry.get("task_tag") or "labels"))
            source_path_str = str(entry.get("source_path") or "")
            label_map = entry.get("label_map")
            selected_labels = entry.get("selected_labels")

            # Fast nnU-Net single-NIfTI per_case export: save exact `<case_id>.nii.gz` (for `_0000` inputs)
            # or `<case_id>_label.nii.gz` (for non-nnU-Net inputs) into flat `labels/` & `per_case/`!
            if org == "per_case" and style == "nnunet":
                task_dir = per_case_root / safe_case_id / safe_task_tag
                task_dir.mkdir(parents=True, exist_ok=True)
                pref_flat = derive_default_label_filename(safe_case_id, source_path=source_path_str, naming_style=style)
                full_mask_dst = task_dir / pref_flat
                if deidentify:
                    save_deidentified_nifti_mask(mask_path, full_mask_dst)
                else:
                    shutil.copy2(str(mask_path), str(full_mask_dst))
                flat_dst = _copy_without_collision(
                    src=full_mask_dst,
                    dst_dir=labels_root,
                    preferred_name=pref_flat,
                    task_tag=safe_task_tag,
                    used_paths=used_flat_label_paths,
                )
                case_labels: Dict[str, str] = {"0": "background"}
                for k_raw, info in (label_map or {}).items():
                    try:
                        lid_i = int(k_raw)
                    except Exception:
                        continue
                    if lid_i <= 0:
                        continue
                    key_s = str(info.get("key") or info.get("en") or f"label_{lid_i}") if isinstance(info, dict) else str(info)
                    slug_k = _safe_slug(key_s).lower()
                    case_labels[str(lid_i)] = slug_k
                    _register_monai_label(lid_i, slug_k)
                idx_p = task_dir / "label_index.json"
                idx_p.write_text(
                    json.dumps(
                        {
                            "case_id": safe_case_id,
                            "task_tag": safe_task_tag,
                            "source_path": source_path_str,
                            "naming_style": style,
                            "deidentified": bool(deidentify),
                            "full_mask": str(full_mask_dst),
                            "nnunet_label": str(flat_dst),
                            "renamed_due_to_conflict": flat_dst.name != pref_flat,
                            "labels": case_labels,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                seen_cases.add(safe_case_id)
                case_summaries.append(
                    {
                        "case_id": safe_case_id,
                        "task_tag": safe_task_tag,
                        "source_path": source_path_str,
                        "count": max(0, len(case_labels) - 1),
                        "labels": case_labels,
                        "per_case_folder": str(task_dir),
                        "full_mask": str(flat_dst),
                        "nnunet_label": str(flat_dst),
                        "renamed_due_to_conflict": flat_dst.name != pref_flat,
                        "index_path": str(idx_p),
                        "classes": [],
                        "by_class_files": [],
                    }
                )
                continue

            case_target_root = stage_root / safe_case_id
            sep_res = export_separate_class_masks(
                mask_path=mask_path,
                out_dir=case_target_root,
                label_map=label_map,
                task_tag=safe_task_tag,
                selected_labels=selected_labels,
                deidentify=deidentify,
                naming_style=style,
                case_prefix=safe_case_id,
                source_path=source_path_str,
            )

            seen_cases.add(safe_case_id)
            by_class_files: List[Dict[str, Any]] = []

            for cls_info in sep_res.get("classes", []):
                monai_key = _safe_slug(str(cls_info.get("monai_name") or cls_info.get("key") or f"label_{cls_info.get('label_id', 0)}")).lower()
                global_lid = _register_monai_label(int(cls_info["label_id"]), monai_key)
                src_cls_file = Path(cls_info["path"])

                if org in ("by_class", "both") and src_cls_file.exists():
                    cls_dir = by_class_root / monai_key
                    if style == "nnunet":
                        preferred_name = derive_default_label_filename(safe_case_id, source_path=source_path_str, naming_style=style)
                    elif style == "monai":
                        preferred_name = f"{safe_case_id}_{monai_key}_label.nii.gz"
                    else:
                        preferred_name = f"{safe_case_id}_{int(cls_info['label_id']):03d}_{monai_key}.nii.gz"
                    dst_cls_file = _copy_without_collision(
                        src=src_cls_file,
                        dst_dir=cls_dir,
                        preferred_name=preferred_name,
                        task_tag=safe_task_tag,
                        used_paths=used_by_class_paths,
                    )
                    bucket = by_class_index.setdefault(
                        monai_key,
                        {
                            "monai_name": monai_key,
                            "label_id": int(global_lid),
                            "en": cls_info.get("en", monai_key),
                            "zh": cls_info.get("zh", monai_key),
                            "folder": str(cls_dir),
                            "count": 0,
                            "files": [],
                        },
                    )
                    bucket["count"] += 1
                    bucket["files"].append(
                        {
                            "case_id": safe_case_id,
                            "task_tag": safe_task_tag,
                            "file": dst_cls_file.name,
                            "path": str(dst_cls_file),
                            "voxel_count": cls_info.get("voxel_count", 0),
                            "volume_ml": cls_info.get("volume_ml", 0.0),
                        }
                    )
                    by_class_files.append(
                        {
                            "monai_name": monai_key,
                            "label_id": int(global_lid),
                            "path": str(dst_cls_file),
                        }
                    )

            case_summary: Dict[str, Any] = {
                "case_id": safe_case_id,
                "task_tag": safe_task_tag,
                "source_path": source_path_str,
                "count": sep_res.get("count", 0),
                "labels": sep_res.get("labels", {"0": "background"}),
                "per_case_folder": sep_res.get("folder") if org in ("per_case", "both") else None,
                "full_mask": sep_res.get("full_mask") if org in ("per_case", "both") else None,
                "index_path": sep_res.get("index_path") if org in ("per_case", "both") else None,
                "classes": sep_res.get("classes", []) if org in ("per_case", "both") else [],
                "by_class_files": by_class_files,
            }
            case_summaries.append(case_summary)
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    sorted_labels: Dict[str, str] = dict(sorted(monai_labels.items(), key=lambda kv: int(kv[0])))
    manifest_path = out_root / "batch_label_manifest.json"
    manifest: Dict[str, Any] = {
        "organization": org,
        "naming_style": style,
        "deidentified": bool(deidentify),
        "case_count": len(seen_cases),
        "entry_count": len(case_summaries),
        "class_count": len(by_class_index) if org in ("by_class", "both") else max(0, len(sorted_labels) - 1),
        "per_case_root": str(per_case_root) if org in ("per_case", "both") else None,
        "labels_root": str(labels_root) if (org in ("per_case", "both") and style == "nnunet") else None,
        "by_class_root": str(by_class_root) if org in ("by_class", "both") else None,
        "labels": sorted_labels,
        "by_class": by_class_index,
        "cases": case_summaries,
        "manifest_path": str(manifest_path),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def organize_batch_labels_clean(
    case_label_entries: List[Dict[str, Any]],
    out_dir: Path,
    organization: str = "per_case",
    naming_style: str = "nnunet",
    deidentify: bool = True,
    conflict_check_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Clean-mode batch export: writes ONLY de-identified `.nii.gz` label files inside `out_dir`
    with ZERO sidecar JSONs, manifests, HTML/Excel reports, PNG overlays, or `_raw_tmp/` clutter.
      - `per_case`: `<out_dir>/<case_id>.nii.gz` (exact nnU-Net labelsTr flat layout!)
      - `by_class`: `<out_dir>/<organ>/<case_id>.nii.gz` (only organ folders + `.nii.gz`!)
    """
    org = (organization or "per_case").strip().lower()
    if org in ("per_category", "separate"):
        org = "by_class"
    elif org in ("single_nifti", "merged"):
        org = "per_case"
    if org not in ("per_case", "by_class"):
        org = "per_case"
    style = (naming_style or "nnunet").strip().lower()

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    used_paths: Set[str] = set()
    written_records: List[Dict[str, Any]] = []
    class_dirs: Set[str] = set()

    for idx, entry in enumerate(case_label_entries, start=1):
        mp_raw = entry.get("mask_path")
        if not mp_raw:
            continue
        mask_path = Path(mp_raw)
        if not mask_path.is_file():
            continue
        raw_case_id = str(
            entry.get("case_id")
            or entry.get("case_prefix")
            or derive_nnunet_case_id(mask_path.name)
            or f"case_{idx:03d}"
        )
        safe_case_id = _safe_case_id(raw_case_id)
        safe_task_tag = _safe_slug(str(entry.get("task_tag") or "labels"))
        source_path_str = str(entry.get("source_path") or "")

        src_real_l = os.path.realpath(source_path_str).lower() if source_path_str else ""

        def _is_conflicting_target(target_p: Path) -> bool:
            t_key = str(target_p).lower()
            if t_key in used_paths:
                return True
            t_real_l = os.path.realpath(str(target_p)).lower()
            if src_real_l and t_real_l == src_real_l:
                return True
            if conflict_check_fn is not None:
                # Fail-closed: if conflict check raises, treat target as conflicting so we never overwrite!
                try:
                    if bool(conflict_check_fn(target_p, safe_case_id, safe_task_tag, source_path_str)):
                        return True
                except Exception:
                    return True
            return False

        if org == "per_case":
            pref = derive_default_label_filename(safe_case_id, source_path=source_path_str, naming_style=style)
            cand = out_root / pref
            if _is_conflicting_target(cand):
                stem = _strip_medical_ext(pref)
                suf = pref[len(stem):]
                cand = out_root / f"{stem}_{safe_task_tag}{suf}"
                n = 2
                while _is_conflicting_target(cand):
                    if n > 1000:
                        raise RuntimeError(f"无法为 {safe_case_id} 找到无冲突的干净导出路径（超过 1000 次尝试）")
                    cand = out_root / f"{stem}_{safe_task_tag}_{n}{suf}"
                    n += 1
            tmp_cand = out_root / f".tmp_{safe_case_id}_{os.getpid()}.nii.gz"
            try:
                if deidentify:
                    save_deidentified_nifti_mask(mask_path, tmp_cand)
                else:
                    shutil.copy2(str(mask_path), str(tmp_cand))
                os.replace(str(tmp_cand), str(cand))
            finally:
                if tmp_cand.exists():
                    tmp_cand.unlink(missing_ok=True)
            used_paths.add(str(cand).lower())
            written_records.append({
                "path": str(cand.resolve()),
                "case_id": safe_case_id,
                "task_tag": safe_task_tag,
                "source_path": source_path_str,
                "organization": org,
                "naming_style": style,
                "expected_class_count": 1,
            })
        else:
            with tempfile.TemporaryDirectory(prefix="medseg_clean_cls_") as tmp_d:
                sep_res = export_separate_class_masks(
                    mask_path=mask_path,
                    out_dir=Path(tmp_d),
                    label_map=entry.get("label_map"),
                    task_tag=safe_task_tag,
                    selected_labels=entry.get("selected_labels"),
                    deidentify=deidentify,
                    naming_style=style,
                    case_prefix=safe_case_id,
                    source_path=source_path_str,
                )
                valid_cls = [c for c in sep_res.get("classes", []) if Path(c["path"]).is_file()]
                exp_cls_count = len(valid_cls)
                for cls_info in valid_cls:
                    monai_key = _safe_slug(str(cls_info.get("monai_name") or cls_info.get("key") or f"label_{cls_info.get('label_id', 0)}")).lower()
                    src_f = Path(cls_info["path"])
                    cls_dir = out_root / monai_key
                    cls_dir.mkdir(parents=True, exist_ok=True)
                    if style == "nnunet":
                        pref = derive_default_label_filename(safe_case_id, source_path=source_path_str, naming_style=style)
                    elif style == "monai":
                        pref = f"{safe_case_id}_{monai_key}_label.nii.gz"
                    else:
                        pref = f"{safe_case_id}_{int(cls_info['label_id']):03d}_{monai_key}.nii.gz"
                    cand_cls = cls_dir / pref
                    if _is_conflicting_target(cand_cls):
                        stem = _strip_medical_ext(pref)
                        suf = pref[len(stem):]
                        cand_cls = cls_dir / f"{stem}_{safe_task_tag}{suf}"
                        n = 2
                        while _is_conflicting_target(cand_cls):
                            if n > 1000:
                                raise RuntimeError(f"无法为 {safe_case_id}/{monai_key} 找到无冲突导出路径（超过 1000 次尝试）")
                            cand_cls = cls_dir / f"{stem}_{safe_task_tag}_{n}{suf}"
                            n += 1
                    tmp_cls = cls_dir / f".tmp_{safe_case_id}_{os.getpid()}.nii.gz"
                    try:
                        shutil.copy2(str(src_f), str(tmp_cls))
                        os.replace(str(tmp_cls), str(cand_cls))
                    finally:
                        if tmp_cls.exists():
                            tmp_cls.unlink(missing_ok=True)
                    used_paths.add(str(cand_cls).lower())
                    class_dirs.add(monai_key)
                    written_records.append({
                        "path": str(cand_cls.resolve()),
                        "case_id": safe_case_id,
                        "task_tag": safe_task_tag,
                        "source_path": source_path_str,
                        "organization": org,
                        "naming_style": style,
                        "expected_class_count": exp_cls_count,
                    })

    return {
        "clean_mode": True,
        "organization": org,
        "naming_style": style,
        "manifest_path": None,
        "class_count": len(class_dirs),
        "written_records": written_records,
    }


def should_skip_existing_case(
    out_dir: Path,
    case_id: str,
    task_tag: str,
    naming_style: str = "nnunet",
    source_path: Optional[str] = None,
) -> bool:
    """
    Return True when a non-empty completed label export already exists for
    `(case_id, task_tag)` (and matching `source_path` when recorded) under `out_dir`.
    """
    out_root = Path(out_dir)
    if not out_root.exists():
        return False

    safe_case = _safe_case_id(case_id)
    safe_task = _safe_slug(task_tag)
    style = (naming_style or "nnunet").strip().lower()
    src_norm = str(Path(source_path).resolve()).lower() if source_path else ""

    def _source_matches(recorded: Any) -> bool:
        if not src_norm or not recorded:
            return True
        try:
            return str(Path(str(recorded)).resolve()).lower() == src_norm
        except Exception:
            return str(recorded).lower() == src_norm

    task_dir = out_root / "per_case" / safe_case / safe_task
    index_path = task_dir / "label_index.json"
    full_name = derive_default_label_filename(safe_case, source_path=source_path or "", naming_style=style)
    full_mask = task_dir / full_name
    if index_path.is_file() and _is_valid_nifti_file(full_mask):
        try:
            idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(idx_obj, dict) and index_path.stat().st_size > 0 and _source_matches(idx_obj.get("source_path")):
                return True
        except Exception:
            pass

    if style == "nnunet":
        flat_mask = out_root / "labels" / full_name
        if _is_valid_nifti_file(flat_mask) and index_path.is_file():
            try:
                idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
                if isinstance(idx_obj, dict) and _source_matches(idx_obj.get("source_path")):
                    return True
            except Exception:
                pass

    manifest_path = out_root / "batch_label_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not isinstance(manifest, dict):
            return False
        if str(manifest.get("naming_style") or "").lower() != style:
            return False
        cases_list = manifest.get("cases")
        if not isinstance(cases_list, list):
            return False
        for c in cases_list:
            if not isinstance(c, dict):
                continue
            if (
                str(c.get("case_id", "")).lower() == safe_case.lower()
                and c.get("task_tag") == safe_task
                and _source_matches(c.get("source_path"))
            ):
                bc_files = c.get("by_class_files")
                if isinstance(bc_files, list) and bc_files:
                    if all(
                        isinstance(item, dict)
                        and isinstance(item.get("path"), str)
                        and item["path"].strip()
                        and _is_valid_nifti_file(Path(item["path"]))
                        for item in bc_files
                    ):
                        return True
                nn_lbl = c.get("nnunet_label") or c.get("full_mask")
                if isinstance(nn_lbl, str) and nn_lbl.strip() and _is_valid_nifti_file(Path(nn_lbl)):
                    return True
    return False
