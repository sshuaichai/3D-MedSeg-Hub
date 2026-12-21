"""
Non-Overlapping Multi-Task & Per-Class Label Composer for 3D MedSeg Hub.

Solves the clinical label-occlusion problem: when two models/classes predict the
same voxel (e.g., a lung nodule overlapping a pulmonary vessel, or a liver lesion
overlapping hepatic veins), merging into a single label volume silently overwrites
one structure.

Output modes:
  - "separate": Save each model/task and each individual class as its own binary
                de-identified NIfTI under `separate_labels/<task_tag>/`. Zero occlusion.
  - "merged":   Overlay all tasks into one uint16 de-identified NIfTI with explicit
                global IDs and priority ordering, plus an `overlap_report.json`.
  - "both":     Save BOTH the merged overlay AND the full unclipped `separate_labels/`
                folder (default & recommended for downstream radiomics/morphometry).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage

from privacy_export import save_deidentified_nifti_mask


_MEDICAL_EXTS: Tuple[str, ...] = (
    ".nii.gz", ".nii", ".nrrd", ".mha", ".mhd",
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm",
)
_NNUNET_PRIMARY_CHANNEL_RE = re.compile(r"^(.*?)_0000$")
_WIN_RESERVED_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def _safe_slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", (text or "label").strip())
    return s.strip("_")[:60] or "label"


def _safe_case_id(text: str) -> str:
    """
    Sanitize a case identifier while preserving original capitalization, underscores, and CJK.
    Escapes Windows reserved device names (`CON`, `NUL`, `PRN`, `AUX`, `COM1..9`, `LPT1..9`)
    and rejects `.` / `..` / empty results, capping at 80 chars for Windows MAX_PATH safety.
    """
    s = re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]+", "_", (text or "case").strip())
    s = re.sub(r"_+", "_", s).strip("_.")
    if not s or s in (".", ".."):
        s = "case"
    s = s[:80].rstrip("_.") or "case"
    head = s.split(".", 1)[0].lower()
    if head in _WIN_RESERVED_NAMES:
        s = f"case_{s}"
    return s


def _extract_medical_stem(path_or_name: Any) -> str:
    """Return the filename stem after stripping known medical / image extensions."""
    raw = str(path_or_name or "").strip()
    if not raw:
        return ""
    p = Path(raw)
    name = p.name or raw
    lower = name.lower()
    for ext in _MEDICAL_EXTS:
        if lower.endswith(ext):
            return name[: -len(ext)]
    if "." in name:
        try:
            is_dir = p.is_dir()
        except OSError:
            is_dir = False
        if not is_dir:
            return p.stem
    return name


def is_nnunet_channel_filename(path_or_name: Any) -> bool:
    """
    Return True iff `path_or_name` follows nnU-Net primary channel naming (`<case>_0000.<ext>`).
    """
    stem = _extract_medical_stem(path_or_name)
    if not stem:
        return False
    m = _NNUNET_PRIMARY_CHANNEL_RE.match(stem)
    return bool(m and m.group(1))


def derive_default_label_filename(
    case_id: str,
    source_path: Any = "",
    naming_style: str = "nnunet",
) -> str:
    """
    Compute the canonical output `.nii.gz` filename for a case:
      - `naming_style == "nnunet"` (smart default):
          * If `source_path` matches nnU-Net `_0000` format (e.g. `LPCD101-image_0000.nii.gz`),
            strip `_0000` -> `<case_id>.nii.gz` (`LPCD101-image.nii.gz`).
          * If `source_path` is provided and does NOT match nnU-Net `_0000` format
            (e.g. `chest_ct.nii.gz`, `busi_01.png`, or a DICOM folder `series_01`),
            append `_label` -> `<original_stem>_label.nii.gz` (avoiding `_label_label`).
          * If `source_path` is omitted/empty, preserve backward-compatible `<case_id>.nii.gz`.
      - `naming_style == "monai"`: `<case_id>_trans.nii.gz`
      - otherwise: `<case_id>_mask.nii.gz`
    """
    safe_case = _safe_case_id(case_id)
    style = (naming_style or "nnunet").strip().lower()
    if style == "nnunet":
        src_str = str(source_path or "").strip()
        if src_str and not is_nnunet_channel_filename(src_str):
            if safe_case.lower().endswith("_label"):
                return f"{safe_case}.nii.gz"
            return f"{safe_case}_label.nii.gz"
        return f"{safe_case}.nii.gz"
    if style == "monai":
        return f"{safe_case}_trans.nii.gz"
    return f"{safe_case}_mask.nii.gz"


def derive_nnunet_case_id(path_or_name: Any, strip_channel: bool = True) -> str:
    """
    Derive an nnU-Net-compliant, order-independent case ID directly from an input path:
      - `BraTS_GLI_1_image_0000.nii.gz` -> `BraTS_GLI_1_image` (strips canonical `_0000` channel)
      - `BraTS_GLI_1_image_0001.nii.gz` -> `BraTS_GLI_1_image_0001` (distinct secondary channel)
      - `AMOS_0126_0000.nii.gz`         -> `AMOS_0126`
      - `kits23_case_00001.nii.gz`      -> `kits23_case_00001` (5-digit IDs untouched)
      - `CT_2024.nii.gz`                -> `CT_2024` (years untouched)
      - `CON_0000.nii.gz`               -> `case_CON` (Windows reserved device name escaped)
    Preserves original letter casing (no forced lowercase) and never emits random hashes.
    """
    stem = _extract_medical_stem(path_or_name)
    if not stem:
        return "case"
    if strip_channel:
        m = _NNUNET_PRIMARY_CHANNEL_RE.match(stem)
        if m and m.group(1):
            stem = m.group(1)
    return _safe_case_id(stem)


def _save_clean_binary_nifti(arr_bool: np.ndarray, affine: np.ndarray, zooms: Tuple[float, float, float], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    u8 = arr_bool.astype(np.uint8)
    hdr = nib.Nifti1Header()
    hdr.set_data_dtype(np.uint8)
    hdr.set_data_shape(u8.shape)
    hdr.set_zooms(zooms)
    hdr.set_xyzt_units(xyz="mm")
    hdr.set_qform(affine, code=1)
    hdr.set_sform(affine, code=1)
    hdr["descrip"] = b""
    hdr["aux_file"] = b""
    hdr["db_name"] = b""
    hdr["intent_name"] = b""
    hdr.extensions.clear()
    nib.save(nib.Nifti1Image(u8, affine.copy(), header=hdr), str(out_path))
    return out_path


def _save_clean_multilabel_nifti(arr_u16: np.ndarray, affine: np.ndarray, zooms: Tuple[float, float, float], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = nib.Nifti1Header()
    hdr.set_data_dtype(np.uint16)
    hdr.set_data_shape(arr_u16.shape)
    hdr.set_zooms(zooms)
    hdr.set_xyzt_units(xyz="mm")
    hdr.set_qform(affine, code=1)
    hdr.set_sform(affine, code=1)
    hdr["descrip"] = b""
    hdr["aux_file"] = b""
    hdr["db_name"] = b""
    hdr["intent_name"] = b""
    hdr.extensions.clear()
    nib.save(nib.Nifti1Image(arr_u16.astype(np.uint16), affine.copy(), header=hdr), str(out_path))
    return out_path


def group_category_key(key: str, en: str = "") -> str:
    """
    Collapse numbered anatomical siblings into one clinical category NIfTI so e.g.
    `rib_left_1..12` and `rib_right_1..12` save as a single `ribs` file (preserving
    their internal label IDs) instead of exploding into 24 separate files.
    """
    s = (key or en or "").strip().lower()
    if re.match(r"^rib_(left|right)_\d+$", s) or re.match(r"^rib_?\d+$", s):
        return "ribs"
    if re.match(r"^vertebrae?_(c|t|l|s)\d+$", s):
        return "vertebrae"
    if re.match(r"^lung_(upper|middle|lower)_lobe_(left|right)$", s):
        return "lungs"
    return _safe_slug(key or en or "label").lower()


def export_separate_class_masks(
    mask_path: Path,
    out_dir: Path,
    label_map: Optional[Dict[Any, Any]] = None,
    task_tag: str = "labels",
    selected_labels: Optional[Iterable[int]] = None,
    deidentify: bool = True,
    naming_style: str = "monai",
    case_prefix: str = "case",
    group_families: bool = True,
    source_path: str = "",
) -> Dict[str, Any]:
    """
    Save classes in `mask_path` as de-identified `.nii.gz` files inside
    `<out_dir>/<task_tag>/` plus a MONAI-compatible `label_index.json`.

    When `group_families=True` (default) and no explicit individual sub-labels were
    requested via `selected_labels`, numbered siblings (`rib_left_1..12`,
    `vertebrae_C1..S1`, `lung_*_lobe_*`) stay grouped inside ONE multi-label NIfTI
    per anatomical category (`ribs`, `vertebrae`, `lungs`), while distinct categories
    (e.g. `ribs` vs `lung_nodules`) remain cleanly separated.
    """
    mask_path = Path(mask_path)
    target_dir = Path(out_dir) / _safe_slug(task_tag)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Preserve exact source spatial grid (orientation, affine, qform/sform) so every
    # exported category NIfTI aligns voxel-for-voxel with full_mask and input image.
    nii = nib.load(str(mask_path))
    mdata = np.rint(np.asarray(nii.dataobj)).astype(np.int32)
    if mdata.ndim == 4:
        mdata = mdata[..., 0]
    affine = nii.affine.copy()
    zraw = nii.header.get_zooms()[:3]
    zooms = (float(zraw[0]), float(zraw[1]), float(zraw[2]))
    vox_ml = (zooms[0] * zooms[1] * zooms[2]) / 1000.0

    sel = {int(x) for x in selected_labels} if selected_labels is not None else None
    use_grouping = bool(group_families and sel is None)
    objs = ndimage.find_objects(mdata)

    # Also save full task mask (de-identified) inside its own folder
    style = (naming_style or "monai").strip().lower()
    safe_case = _safe_case_id(case_prefix)
    full_name = derive_default_label_filename(safe_case, source_path=source_path, naming_style=style)
    full_task_mask = target_dir / full_name
    if deidentify:
        save_deidentified_nifti_mask(mask_path, full_task_mask)
    else:
        _save_clean_multilabel_nifti(mdata.astype(np.uint16), affine, zooms, full_task_mask)

    entries: List[Dict[str, Any]] = []
    monai_labels: Dict[str, str] = {"0": "background"}
    grouped_buckets: Dict[str, Dict[str, Any]] = {}
    for idx, sl in enumerate(objs):
        if sl is None:
            continue
        lid = idx + 1
        if sel is not None and lid not in sel:
            continue
        bin_arr = mdata == lid
        cnt = int(np.count_nonzero(bin_arr))
        if cnt == 0:
            continue
        info = (label_map or {}).get(lid) or (label_map or {}).get(str(lid)) or {}
        if isinstance(info, dict):
            key = str(info.get("key") or info.get("en") or f"label_{lid}")
            en = str(info.get("en") or key)
            zh = str(info.get("zh") or en)
        else:
            key = en = zh = str(info or f"label_{lid}")

        slug_key = _safe_slug(key).lower()
        monai_labels[str(lid)] = slug_key

        if use_grouping:
            gkey = group_category_key(key, en)
            if gkey != slug_key:
                b = grouped_buckets.setdefault(
                    gkey,
                    {
                        "key": gkey,
                        "en": gkey,
                        "zh": {"ribs": "肋骨", "vertebrae": "椎骨", "lungs": "肺叶"}.get(gkey, gkey),
                        "label_ids": [],
                        "voxel_count": 0,
                    },
                )
                b["label_ids"].append(lid)
                b["voxel_count"] += cnt
                continue

        if style == "nnunet":
            fname = f"{safe_case}_{slug_key}.nii.gz"
        elif style == "monai":
            fname = f"{safe_case}_{slug_key}_label.nii.gz"
        else:
            fname = f"{safe_case}_{lid:03d}_{_safe_slug(key)}.nii.gz"
        out_p = target_dir / fname
        _save_clean_binary_nifti(bin_arr, affine, zooms, out_p)
        entries.append(
            {
                "label_id": lid,
                "key": key,
                "monai_name": slug_key,
                "en": en,
                "zh": zh,
                "voxel_count": cnt,
                "volume_ml": round(cnt * vox_ml, 3),
                "file": out_p.name,
                "path": str(out_p),
            }
        )

    # Write grouped anatomical families (e.g., all ribs 1..24 in ONE ribs NIfTI keeping internal IDs)
    for gkey, b in sorted(grouped_buckets.items()):
        keep_ids = b["label_ids"]
        grp_arr = np.where(np.isin(mdata, keep_ids), mdata, 0).astype(np.uint16)
        if style == "nnunet":
            fname = f"{safe_case}_{gkey}.nii.gz"
        elif style == "monai":
            fname = f"{safe_case}_{gkey}_label.nii.gz"
        else:
            fname = f"{safe_case}_{min(keep_ids):03d}_{gkey}.nii.gz"
        out_p = target_dir / fname
        _save_clean_multilabel_nifti(grp_arr, affine, zooms, out_p)
        entries.append(
            {
                "label_id": min(keep_ids),
                "label_ids": keep_ids,
                "key": gkey,
                "monai_name": gkey,
                "en": b["en"],
                "zh": b["zh"],
                "voxel_count": b["voxel_count"],
                "volume_ml": round(b["voxel_count"] * vox_ml, 3),
                "file": out_p.name,
                "path": str(out_p),
            }
        )

    index_path = target_dir / "label_index.json"
    index_obj = {
        "task_tag": task_tag,
        "naming_style": naming_style,
        "count": len(entries),
        "deidentified": bool(deidentify),
        "full_mask": str(full_task_mask),
        "labels": monai_labels,
        "classes": entries,
    }
    index_path.write_text(json.dumps(index_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "task_tag": task_tag,
        "folder": str(target_dir),
        "index_path": str(index_path),
        "full_mask": str(full_task_mask),
        "count": len(entries),
        "labels": monai_labels,
        "classes": entries,
    }


def _priority_rank(task_tag: str, name_en: str) -> int:
    """Higher rank wins voxel overwrite in merged overlay mode (lesions > vessels > organs > bones)."""
    s = f"{task_tag} {name_en}".lower()
    if any(k in s for k in ("nodule", "tumor", "lesion", "cyst", "bleed", "aneurysm", "effusion", "lymph", "fracture", "implant")):
        return 40
    if any(k in s for k in ("vessel", "artery", "arteries", "vein", "aorta", "vena_cava", "portal", "airway")):
        return 30
    if any(k in s for k in ("rib", "vertebra", "bone", "skull", "sternum", "clavicula", "scapula", "hip", "femur", "humerus")):
        return 10
    return 20


def compose_multi_task_outputs(
    task_items: List[Dict[str, Any]],
    out_dir: Path,
    mode: str = "per_category",
    deidentify: bool = True,
    naming_style: str = "monai",
    case_prefix: str = "case",
    group_families: bool = True,
    source_path: str = "",
    merge_strategy: str = "distinct",
) -> Dict[str, Any]:
    """
    Combine outputs from one or more segmentation models/tasks on the SAME image.

    Simple clinical modes:
      - "single_nifti" (alias "merged"): ONE NIfTI preserving all sub-labels.
      - "per_category" (alias "separate"): Separate NIfTI per distinct category inside
        `separate_labels/` (keeping sibling families like ribs 1..24 together in ONE
        `ribs` file unless explicitly requested otherwise).
      - "both" (legacy API compatibility).

    Multi-model `merge_strategy` (applies when `mode` produces a merged NIfTI):
      - "distinct" (default): Keep every model/class with its own global ID (lesions/vessels priority).
      - "union": Bitwise OR all foreground predictions into ONE unified label (ID=1), ideal for multi-model nodule sensitivity.
      - "vote": Strict majority consensus (>= N//2 + 1 models agree for N>=2) into ONE unified label (ID=1) to suppress false positives.
    """
    raw_mode = (mode or "per_category").lower()
    mode_map = {
        "single_nifti": "merged",
        "per_category": "separate",
        "separate": "separate",
        "merged": "merged",
        "both": "both",
    }
    mode = mode_map.get(raw_mode, "separate")
    strategy = (merge_strategy or "distinct").strip().lower()
    if strategy not in ("distinct", "union", "vote"):
        strategy = "distinct"

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    separate_root = out_dir / "separate_labels"

    loaded_tasks: List[Dict[str, Any]] = []
    ref_affine: Optional[np.ndarray] = None
    ref_zooms: Optional[Tuple[float, float, float]] = None
    ref_shape: Optional[Tuple[int, int, int]] = None

    separate_summaries: List[Dict[str, Any]] = []
    for item in task_items:
        mp = Path(item["mask_path"])
        if not mp.exists():
            continue
        tag = _safe_slug(str(item.get("task_tag") or mp.stem))
        lm = item.get("label_map") or {}
        nii = nib.load(str(mp))
        arr = np.rint(np.asarray(nii.dataobj)).astype(np.int32)
        if arr.ndim == 4:
            arr = arr[..., 0]
        if ref_shape is None:
            ref_shape = arr.shape[:3]
            ref_affine = nii.affine.copy()
            zr = nii.header.get_zooms()[:3]
            ref_zooms = (float(zr[0]), float(zr[1]), float(zr[2]))

        if mode in ("separate", "both"):
            sep_res = export_separate_class_masks(
                mp, separate_root, label_map=lm, task_tag=tag, deidentify=deidentify,
                naming_style=naming_style, case_prefix=case_prefix, group_families=group_families,
                source_path=source_path,
            )
            separate_summaries.append(sep_res)

        if arr.shape[:3] != ref_shape:
            raise ValueError(
                f"多模型标签合并失败：任务 {tag} 输出空间尺寸 {arr.shape[:3]} 与参考模型 {ref_shape} 不一致，已中止以避免错位合并。"
            )
        if ref_affine is not None and not np.allclose(nii.affine, ref_affine, rtol=0.0, atol=1e-2):
            raise ValueError(
                f"多模型标签合并失败：任务 {tag} 空间方向/体素矩阵与参考模型不一致，已中止以避免错位叠加。"
            )
        loaded_tasks.append({"task_tag": tag, "array": arr, "label_map": lm})

    result: Dict[str, Any] = {
        "mode": mode,
        "merge_strategy": strategy,
        "separate_root": str(separate_root) if mode in ("separate", "both") else None,
        "separate_tasks": separate_summaries,
        "merged_mask_path": None,
        "merged_label_map": {},
        "overlap_report_path": None,
        "overlaps": [],
    }

    if mode in ("merged", "both") and loaded_tasks and ref_shape is not None and ref_affine is not None and ref_zooms is not None:
        merged = np.zeros(ref_shape, dtype=np.uint16)
        merged_lm: Dict[int, Dict[str, Any]] = {}
        vox_ml = (ref_zooms[0] * ref_zooms[1] * ref_zooms[2]) / 1000.0
        single_task = len(loaded_tasks) == 1
        overlaps: List[Dict[str, Any]] = []
        regions: List[Dict[str, Any]] = []

        if not single_task and strategy in ("union", "vote"):
            # Fast memory-efficient binary fusion without allocating per-class full-volume masks
            n_models = len(loaded_tasks)
            vote_map = np.zeros(ref_shape, dtype=np.uint16)
            target_zh_names: List[str] = []
            source_labels_meta: List[str] = []
            for t in loaded_tasks:
                vote_map += (t["array"] > 0).astype(np.uint16)
                lm_t = t.get("label_map") or {}
                for k_l, v_l in lm_t.items():
                    if str(k_l).lstrip("-").isdigit() and int(k_l) > 0:
                        zh_l = str(v_l.get("zh") or v_l.get("en") or "").strip() if isinstance(v_l, dict) else str(v_l).strip()
                        if zh_l:
                            source_labels_meta.append(f"{t['task_tag']}:{zh_l}")
                            base_zh = zh_l.split("(", 1)[0].split("（", 1)[0].strip()
                            if base_zh and base_zh not in target_zh_names:
                                target_zh_names.append(base_zh)
            target_prefix = f"{target_zh_names[0]} · " if len(target_zh_names) == 1 else ""

            if strategy == "union":
                fused_fg = vote_map >= 1
                fused_key = "merged_union"
                fused_en = f"Multi-Model Union ({n_models} models)"
                fused_zh = f"{target_prefix}多模型并集融合 ({n_models} 模型)"
            else:
                # Strict majority: >=2/2 (intersection) for 2 models, >=2/3 for 3 models, etc.
                min_votes = (n_models // 2) + 1
                fused_fg = vote_map >= min_votes
                fused_key = "merged_consensus"
                fused_en = f"Multi-Model Consensus (>={min_votes}/{n_models})"
                fused_zh = f"{target_prefix}多模型投票共识 (≥{min_votes}/{n_models} 一致)"
            merged[fused_fg] = np.uint16(1)
            merged_lm[1] = {
                "key": fused_key,
                "en": fused_en,
                "zh": fused_zh,
                "source_task": "+".join(t["task_tag"] for t in loaded_tasks),
                "source_labels": source_labels_meta,
                "local_id": 1,
                "priority": 40,
            }
        else:
            # Two-pass deterministic cross-batch global ID assignment:
            # Pass 1 allocates IDs strictly for ALL declared label_map entries across all tasks;
            # Pass 2 appends any undeclared present IDs AFTER all declared IDs so an undeclared
            # label in one case NEVER shifts subsequent models' declared IDs across a batch!
            next_gid = 1
            gid_table: Dict[Tuple[int, int], int] = {}
            task_present_sets: List[Tuple[Set[int], List[int], List[int]]] = []
            for t_idx, t in enumerate(loaded_tasks):
                lm = t["label_map"]
                declared_ids = sorted(
                    int(k) for k in lm.keys() if str(k).lstrip("-").isdigit() and int(k) > 0
                )
                present_ids = [int(v) for v in np.unique(t["array"]) if int(v) > 0]
                present_set = set(present_ids)
                undeclared_present = [lid for lid in present_ids if lid not in declared_ids]
                task_present_sets.append((present_set, declared_ids, undeclared_present))
                for lid in declared_ids:
                    gid_table[(t_idx, lid)] = lid if single_task else next_gid
                    if not single_task:
                        next_gid += 1
            for t_idx, (_pset, _decl, undecl) in enumerate(task_present_sets):
                for lid in undecl:
                    gid_table[(t_idx, lid)] = lid if single_task else next_gid
                    if not single_task:
                        next_gid += 1

            for t_idx, t in enumerate(loaded_tasks):
                tag = t["task_tag"]
                arr = t["array"]
                lm = t["label_map"]
                present_set, declared_ids, undecl = task_present_sets[t_idx]
                for lid in declared_ids + undecl:
                    if lid not in present_set:
                        continue
                    gid = gid_table[(t_idx, lid)]
                    info = lm.get(lid) or lm.get(str(lid)) or {}
                    key = str(info.get("key") or info.get("en") or f"label_{lid}") if isinstance(info, dict) else str(info)
                    en = str(info.get("en") or key) if isinstance(info, dict) else key
                    zh = str(info.get("zh") or en) if isinstance(info, dict) else en
                    regions.append(
                        {
                            "task_tag": tag,
                            "local_id": lid,
                            "global_id": gid,
                            "key": key,
                            "en": en,
                            "zh": zh,
                            "prio": _priority_rank(tag, en),
                            "mask": arr == lid,
                        }
                    )

            # Pairwise cross-task overlap audit (detects e.g. lung_nodules vs lung_vessels!)
            if not single_task:
                for i in range(len(regions)):
                    for j in range(i + 1, len(regions)):
                        a, b = regions[i], regions[j]
                        if a["task_tag"] == b["task_tag"]:
                            continue
                        ov_cnt = int(np.count_nonzero(a["mask"] & b["mask"]))
                        if ov_cnt > 0:
                            va = max(int(np.count_nonzero(a["mask"])), 1)
                            vb = max(int(np.count_nonzero(b["mask"])), 1)
                            overlaps.append(
                                {
                                    "a_task": a["task_tag"],
                                    "a_label": a["zh"],
                                    "a_key": a["key"],
                                    "b_task": b["task_tag"],
                                    "b_label": b["zh"],
                                    "b_key": b["key"],
                                    "overlap_voxels": ov_cnt,
                                    "overlap_volume_ml": round(ov_cnt * vox_ml, 3),
                                    "pct_of_a": round(100.0 * ov_cnt / va, 2),
                                    "pct_of_b": round(100.0 * ov_cnt / vb, 2),
                                }
                            )

            # Independently disambiguate duplicate Chinese AND English names across models
            zh_counts: Dict[str, int] = {}
            en_counts: Dict[str, int] = {}
            for r in regions:
                zh_counts[r["zh"]] = zh_counts.get(r["zh"], 0) + 1
                en_counts[r["en"]] = en_counts.get(r["en"], 0) + 1
            # Paint lowest priority first so lesions/vessels sit cleanly on top in merged view
            regions.sort(key=lambda r: (r["prio"], r["task_tag"], r["local_id"]))
            for r in regions:
                merged[r["mask"]] = np.uint16(r["global_id"])
                disp_zh = f"{r['zh']} [{r['task_tag']}]" if (not single_task and zh_counts.get(r["zh"], 0) > 1) else r["zh"]
                disp_en = f"{r['en']} [{r['task_tag']}]" if (not single_task and en_counts.get(r["en"], 0) > 1) else r["en"]
                merged_lm[r["global_id"]] = {
                    "key": r["key"],
                    "en": disp_en,
                    "zh": disp_zh,
                    "source_task": r["task_tag"],
                    "local_id": r["local_id"],
                    "priority": r["prio"],
                }

        safe_case = _safe_case_id(case_prefix)
        style_m = (naming_style or "monai").strip().lower()
        merged_name = (
            derive_default_label_filename(safe_case, source_path=source_path, naming_style="nnunet")
            if style_m == "nnunet"
            else "merged_labels_deidentified.nii.gz"
        )
        merged_path = out_dir / merged_name
        _save_clean_multilabel_nifti(merged, ref_affine, ref_zooms, merged_path)

        ov_path = out_dir / "overlap_report.json"
        ov_payload = {
            "mode": mode,
            "merge_strategy": strategy,
            "tasks_count": len(loaded_tasks),
            "classes_count": len(merged_lm),
            "overlaps_count": len(overlaps),
            "note": (
                f"已按 {strategy} 策略将 {len(loaded_tasks)} 个模型的前景预测融合为单一标签。"
                if (not single_task and strategy in ("union", "vote"))
                else (
                    "存在重叠时优先在 merged 视图显示病灶/血管；完整无遮挡掩膜请查看 separate_labels/ 子目录。"
                    if overlaps
                    else "各任务标签间未检测到体素重叠。"
                )
            ),
            "overlaps": overlaps,
        }
        ov_path.write_text(json.dumps(ov_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        result["merged_mask_path"] = str(merged_path)
        result["merged_label_map"] = {str(k): v for k, v in merged_lm.items()}
        result["overlap_report_path"] = str(ov_path)
        result["overlaps"] = overlaps

    return result
