"""
Multi-Case 3D Rendering Gallery Manager (4 / 6 / 8-up Comparative 3D & Quad-MPR Showcase).

Supports:
- Drag-and-drop or multi-file / folder loading of paired (image + label) or label-only 3D volumes
- Automatic nnU-Net / MONAI stem pairing (`<case>_0000.nii.gz` <-> `<case>.nii.gz` / `<case>_label.nii.gz`)
- Sibling directory auto-discovery (e.g. `labelsTr_lungnodules` <-> `imagesTr`) strictly READ-ONLY
- Lazy-loaded per-slot volume + mask + cached clinical GLB 3D meshes + fast 2D MPR slice rendering
- Built-in public 3D showcase loader (`assets/public_samples`, with optional `MEDSEG_SHOWCASE_*` local override)
"""

from __future__ import annotations

import io
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
from PIL import Image

from palettes import DEFAULT_PALETTE_ID, build_palette_lut, hex_to_rgb, normalize_hex_color
from privacy_export import render_mask_rgba_slice
from report_generator import LABEL_LUT, label_ids_to_lut_indices
from vtk_renderer import OfflineVTKRenderer
from windowing import resample_slice_arrays_physical

SUPPORTED_VOL_EXTS = (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd")
MAX_GALLERY_SLOTS = 16

_IMG_CH_RE = re.compile(r"^(.*)_0000$", re.IGNORECASE)
_LBL_SFX_RE = re.compile(r"^(.*?)(?:_label|_mask|_seg|_pred)$", re.IGNORECASE)


def _strip_vol_ext(name: str) -> Optional[str]:
    low = name.lower()
    for ext in SUPPORTED_VOL_EXTS:
        if low.endswith(ext):
            return name[: -len(ext)]
    return None


def _is_vol_file(p: Path) -> bool:
    return p.is_file() and _strip_vol_ext(p.name) is not None


def _classify_vol_role(p: Path) -> str:
    """Return 'image' or 'label' using path/name hints first, then fast lightweight NIfTI inspection."""
    stem = _strip_vol_ext(p.name) or p.stem
    if _IMG_CH_RE.match(stem):
        return "image"
    if _LBL_SFX_RE.match(stem):
        return "label"
    parent_l = p.parent.name.lower()
    if any(k in parent_l for k in ("label", "mask", "seg", "pred", "gt")):
        return "label"
    if any(k in parent_l for k in ("imagestr", "imagests", "imagesval", "images", "raw")):
        return "image"
    # Fallback: quick header/data probe
    try:
        nii = nib.load(str(p))
        dt = nii.get_data_dtype()
        arr = np.asarray(nii.dataobj)
        if np.issubdtype(dt, np.integer):
            mn, mx = int(np.min(arr)), int(np.max(arr))
            if mn >= 0 and mx <= 255 and len(np.unique(arr[::4, ::4, ::2])) <= 64:
                return "label"
        else:
            sample = arr[::4, ::4, ::2]
            finite = sample[np.isfinite(sample)]
            if finite.size > 0:
                mn, mx = float(np.min(finite)), float(np.max(finite))
                if mn >= 0.0 and mx <= 64.0 and np.allclose(finite, np.rint(finite), atol=1e-4):
                    return "label"
    except Exception:
        pass
    return "image"


def _canonical_case_stem(p: Path, role: str) -> str:
    stem = _strip_vol_ext(p.name) or p.stem
    if role == "image":
        m = _IMG_CH_RE.match(stem)
        if m and m.group(1):
            return m.group(1)
    else:
        m = _LBL_SFX_RE.match(stem)
        if m and m.group(1):
            return m.group(1)
    return stem


def _find_sibling_image(mask_path: Path, case_stem: str) -> Optional[Path]:
    """Read-only search in sibling `imagesTr` / `images` folders for a matching raw image."""
    parent = mask_path.parent
    grand = parent.parent
    cand_dirs: List[Path] = []
    if grand.is_dir():
        for name in ("imagesTr", "imagesTs", "imagesVal", "images", "img", "raw"):
            d = grand / name
            if d.is_dir() and d != parent:
                cand_dirs.append(d)
    cand_dirs.append(parent)
    for d in cand_dirs:
        for fn in (f"{case_stem}_0000.nii.gz", f"{case_stem}_0000.nii", f"{case_stem}.nii.gz", f"{case_stem}.nii"):
            cand = d / fn
            if cand.is_file() and cand.resolve() != mask_path.resolve():
                return cand
    return None


def _compute_focus_and_stats(m_arr: np.ndarray, zooms: Tuple[float, float, float]) -> Tuple[List[int], int, float, List[int]]:
    fg_mask = m_arr > 0
    fg_voxels = int(np.count_nonzero(fg_mask))
    vox_ml = (float(zooms[0]) * float(zooms[1]) * float(zooms[2])) / 1000.0
    vol_ml = round(fg_voxels * vox_ml, 3)
    present_ids = [int(v) for v in np.unique(m_arr) if int(v) > 0]
    if fg_voxels > 0:
        coords = np.argwhere(fg_mask)
        center = coords.mean(axis=0)
        cx = int(max(0, min(m_arr.shape[0] - 1, round(float(center[0])))))
        cy = int(max(0, min(m_arr.shape[1] - 1, round(float(center[1])))))
        cz = int(max(0, min(m_arr.shape[2] - 1, round(float(center[2])))))
        if fg_mask[cx, cy, cz]:
            focus = [cx, cy, cz]
        else:
            # Centroid landed in empty air (sparse/branching vessels or hollow shell):
            # snap to the actual foreground voxel closest to centroid so 2D slices NEVER open blank!
            dists = np.sum((coords - center) ** 2, axis=1)
            nearest = coords[int(np.argmin(dists))]
            focus = [int(nearest[0]), int(nearest[1]), int(nearest[2])]
    else:
        focus = [m_arr.shape[0] // 2, m_arr.shape[1] // 2, m_arr.shape[2] // 2]
    return focus, fg_voxels, vol_ml, present_ids


@dataclass
class GallerySlot:
    slot_id: str
    case_id: str
    mask_path: Path
    image_path: Optional[Path]
    shape: Tuple[int, int, int]
    zooms: Tuple[float, float, float]
    focus_voxel: List[int]
    fg_voxels: int
    volume_ml: float
    present_ids: List[int]
    modality: str = "CT"
    wl_center: float = -600.0
    wl_width: float = 1500.0
    label_map: Dict[int, Dict[str, str]] = field(default_factory=dict)
    mask_arr: Optional[np.ndarray] = None
    vol_arr: Optional[np.ndarray] = None
    glb_cache: Dict[str, bytes] = field(default_factory=dict)

    def to_meta(self) -> Dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "case_id": self.case_id,
            "mask_path": str(self.mask_path),
            "image_path": str(self.image_path) if self.image_path else "",
            "has_image": bool(self.image_path and self.image_path.is_file()),
            "shape": [int(x) for x in self.shape],
            "zooms": [round(float(z), 3) for z in self.zooms],
            "focus_voxel": list(self.focus_voxel),
            "fg_voxels": self.fg_voxels,
            "volume_ml": self.volume_ml,
            "labels_count": len(self.present_ids),
            "present_ids": list(self.present_ids),
            "modality": self.modality,
            "wl_center": round(float(self.wl_center), 2),
            "wl_width": round(float(self.wl_width), 2),
        }


class GalleryManager:
    """Thread-safe multi-case 3D rendering & comparative quad-MPR gallery state."""

    def __init__(self, project_root: Path, vtk_renderer: Optional[OfflineVTKRenderer] = None):
        self.project_root = Path(project_root).resolve()
        self.vtk_renderer = vtk_renderer or OfflineVTKRenderer()
        self.lock = threading.RLock()
        self.slots: Dict[str, GallerySlot] = {}
        self.slot_order: List[str] = []
        self._vol_lru: List[str] = []
        self._max_cached_vols: int = 8

    def list_slots(self) -> List[Dict[str, Any]]:
        with self.lock:
            return [self.slots[sid].to_meta() for sid in self.slot_order if sid in self.slots]

    def clear_all(self) -> None:
        with self.lock:
            self.slots.clear()
            self.slot_order.clear()
            self._vol_lru.clear()

    def remove_slot(self, slot_id: str) -> bool:
        with self.lock:
            if slot_id in self.slots:
                del self.slots[slot_id]
                self.slot_order = [s for s in self.slot_order if s != slot_id]
                self._vol_lru = [s for s in self._vol_lru if s != slot_id]
                return True
            return False

    def _build_slot(self, mask_path: Path, image_path: Optional[Path], case_id: str) -> GallerySlot:
        nii_m = nib.as_closest_canonical(nib.load(str(mask_path)))
        m_arr = np.rint(np.asarray(nii_m.dataobj)).astype(np.uint16)
        if m_arr.ndim == 4:
            m_arr = m_arr[..., 0]
        zraw = nii_m.header.get_zooms()[:3]
        zooms = (float(zraw[0]) or 1.0, float(zraw[1]) or 1.0, float(zraw[2]) or 1.0)
        focus, fg_vox, vol_ml, present_ids = _compute_focus_and_stats(m_arr, zooms)

        lm: Dict[int, Dict[str, str]] = {}
        for lid in present_ids:
            if len(present_ids) == 1 and ("nodule" in str(mask_path).lower() or "lpcd" in case_id.lower()):
                lm[lid] = {"key": "lung_nodules", "en": "Lung Nodule", "zh": "肺结节"}
            else:
                lm[lid] = {"key": f"lesion_{lid}", "en": f"Structure {lid}", "zh": f"目标结构 #{lid}"}

        is_lung = "nodule" in str(mask_path).lower() or "lpcd" in case_id.lower() or "lung" in str(mask_path).lower()
        wl_c = -600.0 if is_lung else 40.0
        wl_w = 1500.0 if is_lung else 400.0
        mod = "CT"
        if "mri" in str(mask_path).lower() or "brats" in case_id.lower():
            mod = "MR"
            wl_c, wl_w = 500.0, 1000.0

        sid = f"g_{uuid.uuid4().hex[:8]}"
        return GallerySlot(
            slot_id=sid,
            case_id=case_id,
            mask_path=mask_path.resolve(),
            image_path=image_path.resolve() if (image_path and image_path.is_file()) else None,
            shape=(int(m_arr.shape[0]), int(m_arr.shape[1]), int(m_arr.shape[2])),
            zooms=zooms,
            focus_voxel=focus,
            fg_voxels=fg_vox,
            volume_ml=vol_ml,
            present_ids=present_ids,
            modality=mod,
            wl_center=wl_c,
            wl_width=wl_w,
            label_map=lm,
            mask_arr=m_arr,
        )

    def ingest_paths(
        self,
        paths: Optional[List[str]] = None,
        image_dir: str = "",
        label_dir: str = "",
        max_slots: int = 8,
        append: bool = True,
        require_non_empty: bool = False,
    ) -> Dict[str, Any]:
        """Auto-pair dropped or picked files/folders into Gallery slots (strictly read-only)."""
        limit = max(1, min(MAX_GALLERY_SLOTS, int(max_slots or 8)))
        img_map: Dict[str, Path] = {}
        lbl_map: Dict[str, Path] = {}
        lbl_order: List[str] = []

        def _register_file(fp: Path, forced_role: Optional[str] = None) -> None:
            if not _is_vol_file(fp):
                return
            role = forced_role or _classify_vol_role(fp)
            stem = _canonical_case_stem(fp, role)
            key = stem.lower()
            if role == "image":
                img_map.setdefault(key, fp)
            else:
                if key not in lbl_map:
                    lbl_order.append(key)
                lbl_map[key] = fp

        if image_dir:
            d_img = Path(image_dir)
            if d_img.is_dir():
                for child in sorted(d_img.iterdir()):
                    if _is_vol_file(child):
                        _register_file(child, forced_role="image")
        if label_dir:
            d_lbl = Path(label_dir)
            if d_lbl.is_dir():
                for child in sorted(d_lbl.iterdir()):
                    if _is_vol_file(child):
                        _register_file(child, forced_role="label")

        for raw in (paths or []):
            p = Path(str(raw).strip())
            if not p.exists():
                continue
            if p.is_file():
                _register_file(p)
            elif p.is_dir():
                # Scan top-level only (consistent with user's top-level preference!)
                for child in sorted(p.iterdir()):
                    if _is_vol_file(child):
                        _register_file(child)

        # If user dropped ONLY images, look for sibling label dirs
        if not lbl_order and img_map:
            for key, ip in img_map.items():
                stem = _canonical_case_stem(ip, "image")
                grand = ip.parent.parent
                if grand.is_dir():
                    for d in sorted(grand.iterdir()):
                        if d.is_dir() and any(tok in d.name.lower() for tok in ("label", "mask", "seg")):
                            for fn in (f"{stem}.nii.gz", f"{stem}_label.nii.gz", f"{stem}.nii"):
                                cand = d / fn
                                if cand.is_file():
                                    lbl_map[key] = cand
                                    lbl_order.append(key)
                                    break
                            if key in lbl_map:
                                break

        if not append:
            self.clear_all()

        with self.lock:
            existing_masks = {str(s.mask_path).lower() for s in self.slots.values()}
            existing_by_stem = {s.case_id.lower(): s for s in self.slots.values()}
            # If user dropped raw images matching ALREADY loaded label-only slots, attach them!
            attached_images = 0
            for key, ip in img_map.items():
                if key in existing_by_stem and existing_by_stem[key].image_path is None:
                    existing_by_stem[key].image_path = ip.resolve()
                    existing_by_stem[key].vol_arr = None
                    attached_images += 1

        added: List[Dict[str, Any]] = []
        skipped_empty = 0
        errors: List[str] = []

        for key in lbl_order:
            with self.lock:
                if len(self.slot_order) >= limit and not append:
                    break
                if len(self.slot_order) >= MAX_GALLERY_SLOTS:
                    break
            mp = lbl_map[key]
            if str(mp.resolve()).lower() in existing_masks:
                continue
            case_stem = _canonical_case_stem(mp, "label")
            ip = img_map.get(key) or _find_sibling_image(mp, case_stem)
            try:
                slot = self._build_slot(mp, ip, case_stem)
                if require_non_empty and slot.fg_voxels < 50:
                    skipped_empty += 1
                    continue
                with self.lock:
                    self.slots[slot.slot_id] = slot
                    self.slot_order.append(slot.slot_id)
                    existing_masks.add(str(slot.mask_path).lower())
                added.append(slot.to_meta())
                if len(added) >= limit:
                    break
            except Exception as exc:
                errors.append(f"{mp.name}: {exc}")

        return {
            "ok": True,
            "added_count": len(added),
            "attached_images": attached_images,
            "skipped_empty": skipped_empty,
            "errors": errors[:10],
            "slots": self.list_slots(),
        }

    def load_lung_nodule_showcase(
        self,
        limit: int = 8,
        image_dir: str = "",
        label_dir: str = "",
    ) -> Dict[str, Any]:
        """Load 4/6/8 paired 3D cases (optional local folder override or bundled public demos)."""
        limit = max(1, min(MAX_GALLERY_SLOTS, int(limit or 8)))
        d_img = Path(image_dir) if image_dir else None
        d_lbl = Path(label_dir) if label_dir else None
        if d_lbl and d_lbl.is_dir():
            res = self.ingest_paths(
                image_dir=str(d_img) if (d_img and d_img.is_dir()) else "",
                label_dir=str(d_lbl),
                max_slots=limit,
                append=False,
                require_non_empty=True,
            )
            if res["added_count"] > 0:
                res["source"] = str(d_lbl)
                return res

        # Graceful fallback to curated fast 3D CT/MRI public showcases inside project assets
        self.clear_all()
        pub_root = self.project_root / "assets" / "public_samples"
        preferred_dirs = [
            "ct_kits23_renal",
            "ct_liver_vessels",
            "ct_lung_vessels",
            "ct_liver_segments",
            "ct_synapse_abdomen",
            "mri_brats_4seq",
            "mri_vertebrae_mr",
            "mri_acdc_cardiac",
        ]
        cands: List[Tuple[Path, Optional[Path], str]] = []
        seen_parents: set[str] = set()
        if pub_root.is_dir():
            for dname in preferred_dirs:
                sub = pub_root / dname
                if not sub.is_dir():
                    continue
                masks = sorted(sub.glob("*mask*.nii.gz"))
                if not masks:
                    continue
                vols = [v for v in sorted(sub.glob("*.nii.gz")) if "mask" not in v.name.lower()]
                cands.append((masks[0], vols[0] if vols else None, dname))
                seen_parents.add(dname)
            for mp in sorted(pub_root.rglob("*mask*.nii.gz")):
                parent = mp.parent
                if parent.name in seen_parents or parent.name.startswith("us_") or "hd" in mp.name.lower():
                    continue
                vols = [v for v in sorted(parent.glob("*.nii.gz")) if "mask" not in v.name.lower()]
                cands.append((mp, vols[0] if vols else None, parent.name))
                seen_parents.add(parent.name)
        added: List[Dict[str, Any]] = []
        for mp, ip, cid in cands[:limit]:
            try:
                slot = self._build_slot(mp, ip, cid)
                with self.lock:
                    self.slots[slot.slot_id] = slot
                    self.slot_order.append(slot.slot_id)
                added.append(slot.to_meta())
            except Exception:
                continue
        return {
            "ok": True,
            "added_count": len(added),
            "source": "assets/public_samples",
            "slots": self.list_slots(),
        }

    def _ensure_volume_loaded(self, slot: GallerySlot) -> Optional[np.ndarray]:
        if slot.vol_arr is not None:
            if slot.slot_id in self._vol_lru:
                self._vol_lru.remove(slot.slot_id)
            self._vol_lru.append(slot.slot_id)
            return slot.vol_arr
        if not slot.image_path or not slot.image_path.is_file():
            return None
        nii_v = nib.as_closest_canonical(nib.load(str(slot.image_path)))
        v_arr = np.asarray(nii_v.dataobj, dtype=np.float32)
        if v_arr.ndim == 4:
            v_arr = v_arr[..., 0]
        if v_arr.shape == slot.shape:
            # Auto-compute modality windowing once for non-CT (MRI/US) volumes
            if slot.modality != "CT":
                try:
                    sample = v_arr[::4, ::4, ::2]
                    nz = sample[np.isfinite(sample) & (sample > 0)]
                    if nz.size > 16:
                        p2, p98 = float(np.percentile(nz, 2)), float(np.percentile(nz, 98))
                        slot.wl_center = (p2 + p98) * 0.5
                        slot.wl_width = max(1e-6, p98 - p2)
                except Exception:
                    pass
            slot.vol_arr = v_arr
            if slot.slot_id in self._vol_lru:
                self._vol_lru.remove(slot.slot_id)
            self._vol_lru.append(slot.slot_id)
            while len(self._vol_lru) > self._max_cached_vols:
                evict_id = self._vol_lru.pop(0)
                if evict_id != slot.slot_id and evict_id in self.slots:
                    self.slots[evict_id].vol_arr = None
            return v_arr
        return None

    def get_mesh_glb(self, slot_id: str, preset: str = "cinematic") -> Optional[bytes]:
        with self.lock:
            slot = self.slots.get(slot_id)
            if slot is None:
                return None
            cached = slot.glb_cache.get(preset)
            if cached:
                return cached
            mpath = slot.mask_path
            lm = dict(slot.label_map)
        if not self.vtk_renderer.is_available():
            return None
        glb = self.vtk_renderer.export_glb_bytes(mpath, lm, preset=preset)
        if glb:
            with self.lock:
                if slot_id in self.slots:
                    self.slots[slot_id].glb_cache[preset] = glb
        return glb

    def render_slice_png(
        self,
        slot_id: str,
        plane: str = "axial",
        idx: int = 0,
        wl: Optional[float] = None,
        ww: Optional[float] = None,
        alpha: float = 0.55,
        mask_only: bool = False,
        palette_id: Optional[str] = None,
        override_color: Optional[str] = None,
    ) -> Optional[bytes]:
        with self.lock:
            slot = self.slots.get(slot_id)
            if slot is None:
                return None
            msk = slot.mask_arr
            vol = None if mask_only else self._ensure_volume_loaded(slot)
            zooms = slot.zooms
            eff_wl = slot.wl_center if wl is None else float(wl)
            eff_ww = max(1e-6, slot.wl_width if ww is None else float(ww))

        if msk is None and vol is None:
            return None
        ref = vol.shape if vol is not None else msk.shape
        p = plane.lower()
        if p == "axial":
            i = max(0, min(ref[2] - 1, int(idx)))
            img_2d = np.rot90(vol[:, :, i]) if vol is not None else None
            m_2d = np.rot90(msk[:, :, i]) if (msk is not None and msk.shape == ref) else None
        elif p == "coronal":
            i = max(0, min(ref[1] - 1, int(idx)))
            img_2d = np.rot90(vol[:, i, :]) if vol is not None else None
            m_2d = np.rot90(msk[:, i, :]) if (msk is not None and msk.shape == ref) else None
        else:
            i = max(0, min(ref[0] - 1, int(idx)))
            img_2d = np.rot90(vol[i, :, :]) if vol is not None else None
            m_2d = np.rot90(msk[i, :, :]) if (msk is not None and msk.shape == ref) else None

        norm_ov = normalize_hex_color(override_color)
        active_lut = build_palette_lut(palette_id or DEFAULT_PALETTE_ID, size=256)

        if mask_only or img_2d is None:
            if m_2d is None:
                rgba = np.zeros((64, 64, 4), dtype=np.uint8)
            else:
                _, m_2d = resample_slice_arrays_physical(None, m_2d, p, zooms, max_dim=768)
                h, w = m_2d.shape
                rgba = np.zeros((h, w, 4), dtype=np.uint8)
                fg = m_2d > 0
                if np.any(fg):
                    if norm_ov:
                        rgba[fg, :3] = hex_to_rgb(norm_ov)
                    else:
                        rgba[fg, :3] = active_lut[np.clip(m_2d[fg], 1, 255)]
                    rgba[fg, 3] = int(max(60, min(255, alpha * 255)))
            buf = io.BytesIO()
            Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
            return buf.getvalue()

        low, high = eff_wl - eff_ww / 2.0, eff_wl + eff_ww / 2.0
        clean_2d = np.nan_to_num(img_2d.astype(np.float32, copy=False), nan=low, posinf=high, neginf=low)
        gray = (np.clip((clean_2d - low) / max(high - low, 1e-6), 0.0, 1.0) * 255.0).astype(np.uint8)
        gray, m_2d = resample_slice_arrays_physical(gray, m_2d, p, zooms, max_dim=768)
        rgb = np.stack([gray, gray, gray], axis=-1)
        if m_2d is not None and alpha > 0 and m_2d.shape == gray.shape:
            fg = m_2d > 0
            if np.any(fg):
                if norm_ov:
                    cols = np.array(hex_to_rgb(norm_ov), dtype=np.float32)
                else:
                    cols = active_lut[np.clip(m_2d[fg], 1, 255)].astype(np.float32)
                rgb[fg] = np.clip((1.0 - alpha) * rgb[fg].astype(np.float32) + alpha * cols, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()
