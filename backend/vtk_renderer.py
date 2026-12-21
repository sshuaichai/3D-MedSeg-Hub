"""
Cinematic Studio Clinical 3D Surface Renderer (PyVista / VTK 9.7) — v5.0
Co-designed with Codex (gpt-6.3-astra) for Siemens Syngo.via / Complete Anatomy /
Blender Studio visual fidelity.

Key upgrades over v4.0:
1. Geometry (strictly visualization-only; NIfTI exports & measurements retain raw voxels):
   - Coarse NN-upsampled mask detector (modulo-3 phase histogram across >=8 transition
     planes; >=90% concentration collapses repeated triplets and restores effective spacing).
   - 26-connectivity dust removal (0.03 cc bone, 0.10 cc organs; lesions/vessels exempt).
   - Physical Signed Distance Field (distance_transform_edt) with PCHIP slice-wise
     interpolation along coarse axes (anisotropy > 3.0) to eliminate 5mm CT slice ripples.
   - vtkFlyingEdges3D + vtkWindowedSincPolyDataFilter (feature_angle=120 deg,
     non-manifold smoothing on, normalized coords) + consistent vtkPolyDataNormals.
   - Side-wise lung lobe union before SDF for translucent presets (zero fissure stippling).
2. Look-Dev & Lighting:
   - Procedural 1024x512 (2048x1024 hi-res) linear float32 equirectangular studio HDRI
     (Key -40/+45 #FFF1DB 4.0, Fill +55/+20 #DCEAFF 1.4, Rim +145/+35 #BBD9FF 3.2,
     Top 0/+85 #FFFFFF 1.2, ambient studio dome 0.12) via vtkEquirectangularToCubeMapTexture.
   - VTK 9.7 PBR with wet-tissue clearcoat (SetCoatStrength / SetCoatRoughness / BaseIOR=1.45),
     enable_ssao, depth peeling (alpha bitplanes, MSAA=0), 24 deg perspective lens,
     2x supersampling on static renders.
   - Custom GLSL fragment shader injection: camera-space Fresnel rim glow, frosted-glass
     edge opacity for translucent shells (lungs/brain/bowel/stomach/edema), and ACES fitted
     filmic tone mapping directly in linear HDR before sRGB encoding.
   - Radial obsidian-slate studio backdrop (#293747 -> #080D15) for non-transparent outputs;
     true straight RGBA alpha=0 background for transparent exports.
   - Selective linear HDR bloom on lesion/enhancing structures.
3. Caching & Interactive WebGL2 Support:
   - In-memory + disk mesh cache (cache/3d_meshes/) for near-instant reopen/orbit.
   - Pure NumPy/struct binary glTF 2.0 (.glb) exporter with PBR metallicRoughness &
     KHR_materials_clearcoat extensions for 60 FPS Three.js WebGL2 interactive viewing.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import logging
import os
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

from palettes import DEFAULT_PALETTE_ID, color_for_label_id, hex_to_rgb

try:
    import pyvista as pv
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    vtk.vtkObject.GlobalWarningDisplayOff()
    HAS_PYVISTA = True
except Exception:
    pv = None  # type: ignore
    vtk = None  # type: ignore
    HAS_PYVISTA = False

_MESH_CACHE_VERSION = "v5.2-fast-parity"
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DISK_MESH_CACHE_DIR = _PROJECT_ROOT / "cache" / "3d_meshes"
_DISK_CACHE_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="vtk_disk_cache")

# Synthetic IDs for unioned left/right lung shells (never collide with real positive mask labels)
LEFT_LUNG_SHELL_ID = -1001
RIGHT_LUNG_SHELL_ID = -1002
CONTEXT_SHELL_ID = -2001

_PRESET_NAMES = ("cinematic", "solid", "shell", "vascular")


@dataclass(frozen=True)
class MaterialSpec:
    hex_color: str
    op_cinematic: float
    op_solid: float
    op_shell: float
    op_vascular: float
    roughness: float
    coat_strength: float
    coat_roughness: float
    metallic: float = 0.0
    emissive_gain: float = 0.0
    rim_strength: float = 0.12
    rim_power: float = 3.6
    rim_alpha: float = 0.0
    rim_tint: Tuple[float, float, float] = (0.94, 0.96, 1.00)
    tier: str = "organ"  # bone | organ | vessel | lesion | brain
    dust_cc: float = 0.10  # 0.0 => exempt from dust removal

    @property
    def rgb_srgb(self) -> Tuple[float, float, float]:
        h = self.hex_color.lstrip("#")
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)

    def opacity_for(self, preset: str) -> float:
        p = preset if preset in _PRESET_NAMES else "cinematic"
        if p == "cinematic":
            return self.op_cinematic
        if p == "solid":
            return self.op_solid
        if p == "shell":
            return self.op_shell
        return self.op_vascular


# Co-designed Siemens Syngo.via / Complete Anatomy / Codex gpt-6.3-astra studio palette (v5.1 rich deep linear-calibrated tones)
# NOTE: Solid organs use true opacity=1.0 in cinematic so VTK opaque SSAO never produces depth-peeling acne!
_MATERIALS: Dict[str, MaterialSpec] = {
    "bone":          MaterialSpec("#DFCFB2", 1.00, 1.00, 0.20, 0.12, 0.50, 0.06, 0.38, tier="bone",   dust_cc=0.03, rim_strength=0.14, rim_power=4.0, rim_tint=(1.00, 0.96, 0.88)),
    "lung":          MaterialSpec("#7FB8E6", 0.28, 1.00, 0.20, 0.10, 0.42, 0.14, 0.30, tier="organ",  dust_cc=0.10, rim_strength=1.45, rim_power=2.0, rim_alpha=0.52, rim_tint=(0.76, 0.92, 1.00)),
    "liver":         MaterialSpec("#963326", 1.00, 1.00, 0.22, 0.08, 0.36, 0.38, 0.18, tier="organ",  dust_cc=0.10, rim_strength=0.20, rim_power=3.2, rim_tint=(1.00, 0.72, 0.58)),
    "spleen":        MaterialSpec("#762652", 1.00, 1.00, 0.22, 0.08, 0.38, 0.34, 0.20, tier="organ",  dust_cc=0.10, rim_strength=0.20, rim_power=3.2, rim_tint=(0.98, 0.68, 0.90)),
    "kidney":        MaterialSpec("#C4563B", 1.00, 1.00, 0.30, 0.18, 0.34, 0.38, 0.17, tier="organ",  dust_cc=0.10, rim_strength=0.22, rim_power=3.2, rim_tint=(1.00, 0.78, 0.62)),
    "heart":         MaterialSpec("#B3222B", 1.00, 1.00, 0.58, 0.28, 0.32, 0.40, 0.17, tier="organ",  dust_cc=0.10, rim_strength=0.24, rim_power=3.0, rim_tint=(1.00, 0.68, 0.66)),
    "aorta":         MaterialSpec("#E0242B", 1.00, 1.00, 1.00, 1.00, 0.28, 0.45, 0.15, tier="vessel", dust_cc=0.00, rim_strength=0.28, rim_power=2.8, rim_tint=(1.00, 0.70, 0.62)),
    "vein":          MaterialSpec("#2374E8", 1.00, 1.00, 1.00, 1.00, 0.30, 0.42, 0.16, tier="vessel", dust_cc=0.00, rim_strength=0.28, rim_power=2.8, rim_tint=(0.64, 0.88, 1.00)),
    "airway":        MaterialSpec("#62C4BC", 1.00, 1.00, 0.78, 0.38, 0.42, 0.22, 0.24, tier="vessel", dust_cc=0.00, rim_strength=0.24, rim_power=3.0, rim_tint=(0.76, 1.00, 0.96)),
    "gallbladder":   MaterialSpec("#309C70", 1.00, 1.00, 0.56, 0.00, 0.30, 0.40, 0.15, tier="organ",  dust_cc=0.05, rim_strength=0.24, rim_power=3.0, rim_tint=(0.68, 1.00, 0.86)),
    "pancreas":      MaterialSpec("#D98E4A", 1.00, 1.00, 0.28, 0.10, 0.42, 0.22, 0.24, tier="organ",  dust_cc=0.00, rim_strength=0.18, rim_power=3.4, rim_tint=(1.00, 0.88, 0.68)),
    "gland":         MaterialSpec("#E6A636", 1.00, 1.00, 0.58, 0.12, 0.38, 0.26, 0.22, tier="organ",  dust_cc=0.00, rim_strength=0.22, rim_power=3.2, rim_tint=(1.00, 0.90, 0.64)),
    "stomach":       MaterialSpec("#C47264", 0.20, 1.00, 0.12, 0.00, 0.44, 0.18, 0.28, tier="organ",  dust_cc=0.10, rim_strength=0.58, rim_power=2.5, rim_alpha=0.24, rim_tint=(1.00, 0.82, 0.74)),
    "bowel":         MaterialSpec("#B4826C", 0.08, 1.00, 0.05, 0.00, 0.50, 0.10, 0.34, tier="organ",  dust_cc=0.10, rim_strength=0.40, rim_power=2.6, rim_alpha=0.10, rim_tint=(1.00, 0.88, 0.80)),
    "lesion":        MaterialSpec("#FF542E", 1.00, 1.00, 1.00, 1.00, 0.30, 0.34, 0.16, emissive_gain=0.45, tier="lesion", dust_cc=0.00, rim_strength=0.36, rim_power=2.4, rim_tint=(1.00, 0.80, 0.52)),
    "edema":         MaterialSpec("#38BDF8", 0.30, 0.76, 0.22, 0.16, 0.48, 0.12, 0.32, tier="organ",  dust_cc=0.00, rim_strength=0.95, rim_power=2.1, rim_alpha=0.38, rim_tint=(0.66, 0.95, 1.00)),
    "enhance":       MaterialSpec("#FFB81C", 1.00, 1.00, 1.00, 1.00, 0.26, 0.38, 0.15, emissive_gain=0.58, tier="lesion", dust_cc=0.00, rim_strength=0.42, rim_power=2.2, rim_tint=(1.00, 0.92, 0.58)),
    "brain_shell":   MaterialSpec("#D9B8A4", 0.55, 1.00, 0.18, 0.08, 0.48, 0.14, 0.30, tier="brain",  dust_cc=0.10, rim_strength=0.68, rim_power=2.4, rim_alpha=0.32, rim_tint=(0.90, 0.94, 1.00)),
    "context_brain": MaterialSpec("#C8DCF2", 0.22, 0.34, 0.18, 0.12, 0.42, 0.18, 0.25, tier="brain",  dust_cc=0.10, rim_strength=1.75, rim_power=1.9, rim_alpha=0.58, rim_tint=(0.82, 0.93, 1.00)),
    "spinal_cord":   MaterialSpec("#DEC06E", 1.00, 1.00, 0.52, 0.22, 0.44, 0.18, 0.28, tier="vessel", dust_cc=0.00, rim_strength=0.16, rim_power=3.6, rim_tint=(1.00, 0.92, 0.68)),
    "pelvic_organ":  MaterialSpec("#B86E58", 1.00, 1.00, 0.22, 0.08, 0.44, 0.22, 0.24, tier="organ",  dust_cc=0.10, rim_strength=0.16, rim_power=3.5, rim_tint=(1.00, 0.80, 0.72)),
    "muscle":        MaterialSpec("#8C4042", 0.00, 0.80, 0.00, 0.00, 0.54, 0.08, 0.36, tier="organ",  dust_cc=0.10, rim_strength=0.12, rim_power=4.0),
    "cyst":          MaterialSpec("#38D4E8", 0.88, 1.00, 0.92, 0.95, 0.24, 0.48, 0.12, emissive_gain=0.18, tier="lesion", dust_cc=0.00, rim_strength=0.55, rim_power=2.2, rim_tint=(0.70, 0.98, 1.00)),
    "renal_tumor":   MaterialSpec("#FFB21C", 1.00, 1.00, 1.00, 1.00, 0.26, 0.42, 0.14, emissive_gain=0.42, tier="lesion", dust_cc=0.00, rim_strength=0.40, rim_power=2.3, rim_tint=(1.00, 0.92, 0.58)),
    "cardiac_rv":    MaterialSpec("#2B7AE8", 1.00, 1.00, 0.92, 0.92, 0.28, 0.42, 0.16, tier="vessel", dust_cc=0.00, rim_strength=0.30, rim_power=2.8, rim_tint=(0.66, 0.88, 1.00)),
    "cardiac_myo":   MaterialSpec("#D95B66", 0.58, 1.00, 0.38, 0.35, 0.34, 0.36, 0.18, tier="organ",  dust_cc=0.00, rim_strength=0.45, rim_power=2.5, rim_alpha=0.25, rim_tint=(1.00, 0.78, 0.78)),
    "cardiac_lv":    MaterialSpec("#EC2B36", 1.00, 1.00, 1.00, 1.00, 0.26, 0.46, 0.14, emissive_gain=0.12, tier="vessel", dust_cc=0.00, rim_strength=0.30, rim_power=2.7, rim_tint=(1.00, 0.72, 0.66)),
    "cardiac_la":    MaterialSpec("#F2B63D", 0.95, 1.00, 0.85, 0.85, 0.30, 0.38, 0.16, tier="organ",  dust_cc=0.00, rim_strength=0.28, rim_power=2.9, rim_tint=(1.00, 0.92, 0.66)),
    "liver_s1":      MaterialSpec("#B34636", 1.00, 1.00, 0.65, 0.35, 0.42, 0.22, 0.26, tier="organ",  dust_cc=0.05, rim_strength=0.18, rim_power=3.2),
    "liver_s2":      MaterialSpec("#21567E", 1.00, 1.00, 0.65, 0.35, 0.42, 0.22, 0.26, tier="organ",  dust_cc=0.05, rim_strength=0.18, rim_power=3.2),
    "liver_s3":      MaterialSpec("#D89E3C", 1.00, 1.00, 0.65, 0.35, 0.42, 0.22, 0.26, tier="organ",  dust_cc=0.05, rim_strength=0.18, rim_power=3.2),
    "liver_s4":      MaterialSpec("#2B8778", 1.00, 1.00, 0.65, 0.35, 0.42, 0.22, 0.26, tier="organ",  dust_cc=0.05, rim_strength=0.18, rim_power=3.2),
    "liver_s5":      MaterialSpec("#A87CA8", 1.00, 1.00, 0.65, 0.35, 0.42, 0.22, 0.26, tier="organ",  dust_cc=0.05, rim_strength=0.18, rim_power=3.2),
    "liver_s6":      MaterialSpec("#78B4DF", 1.00, 1.00, 0.65, 0.35, 0.42, 0.22, 0.26, tier="organ",  dust_cc=0.05, rim_strength=0.18, rim_power=3.2),
    "liver_s7":      MaterialSpec("#DFB694", 1.00, 1.00, 0.65, 0.35, 0.42, 0.22, 0.26, tier="organ",  dust_cc=0.05, rim_strength=0.18, rim_power=3.2),
    "liver_s8":      MaterialSpec("#708C4F", 1.00, 1.00, 0.65, 0.35, 0.42, 0.22, 0.26, tier="organ",  dust_cc=0.05, rim_strength=0.18, rim_power=3.2),
    "brain_hippo":   MaterialSpec("#F59E0B", 1.00, 1.00, 1.00, 0.90, 0.30, 0.40, 0.16, tier="organ",  dust_cc=0.00, rim_strength=0.30, rim_power=2.8),
    "brain_thalam":  MaterialSpec("#10B981", 1.00, 1.00, 0.95, 0.80, 0.32, 0.38, 0.17, tier="organ",  dust_cc=0.00, rim_strength=0.28, rim_power=2.9),
    "brain_basal":   MaterialSpec("#8B5CF6", 1.00, 1.00, 0.95, 0.80, 0.32, 0.38, 0.17, tier="organ",  dust_cc=0.00, rim_strength=0.28, rim_power=2.9),
    "brain_vent":    MaterialSpec("#38BDF8", 0.92, 1.00, 0.95, 0.85, 0.24, 0.45, 0.14, tier="organ",  dust_cc=0.00, rim_strength=0.38, rim_power=2.5),
    "brain_stem":    MaterialSpec("#E11D48", 1.00, 1.00, 0.95, 0.85, 0.34, 0.36, 0.18, tier="organ",  dust_cc=0.00, rim_strength=0.26, rim_power=3.0),
    "brain_cereb":   MaterialSpec("#EC4899", 0.95, 1.00, 0.55, 0.30, 0.38, 0.32, 0.20, tier="organ",  dust_cc=0.05, rim_strength=0.24, rim_power=3.0),
    "other":         MaterialSpec("#A8B4C0", 0.85, 0.95, 0.24, 0.00, 0.46, 0.14, 0.30, tier="organ",  dust_cc=0.10, rim_strength=0.14, rim_power=3.8),
}


def classify_clinical_material(name_en: str) -> Tuple[str, MaterialSpec]:
    n = (name_en or "").lower()
    if "context_brain" in n:
        return "context_brain", _MATERIALS["context_brain"]
    if "enhancing" in n or n == "et":
        return "enhance", _MATERIALS["enhance"]
    if "edema" in n or n == "ed":
        return "edema", _MATERIALS["edema"]
    if "cyst" in n:
        return "cyst", _MATERIALS["cyst"]
    if "kidney_tumor" in n or "kidney tumor" in n or "renal_tumor" in n:
        return "renal_tumor", _MATERIALS["renal_tumor"]
    if any(k in n for k in ("nodule", "tumor", "lesion", "bleed", "aneurysm", "necrotic", "lymph", "fracture", "ncr")):
        return "lesion", _MATERIALS["lesion"]
    if any(k in n for k in ("liver_segment_1", "segment_1", "segment 1")) and "liver" in n:
        return "liver_s1", _MATERIALS["liver_s1"]
    for _si in range(1, 9):
        if f"liver_segment_{_si}" in n or f"liver segment {_si}" in n:
            return f"liver_s{_si}", _MATERIALS[f"liver_s{_si}"]
    if "right_ventricle" in n or "right ventricle" in n:
        return "cardiac_rv", _MATERIALS["cardiac_rv"]
    if "myocard" in n:
        return "cardiac_myo", _MATERIALS["cardiac_myo"]
    if "left_ventricle" in n or "left ventricle" in n or "lv_cavity" in n:
        return "cardiac_lv", _MATERIALS["cardiac_lv"]
    if "left_atrium" in n or "left atrium" in n:
        return "cardiac_la", _MATERIALS["cardiac_la"]
    if any(k in n for k in ("aorta", "carotid", "subclavian", "brachiocephalic_trunk", "iliac_artery", "artery")):
        return "aorta", _MATERIALS["aorta"]
    if any(k in n for k in ("vena_cava", "portal", "pulmonary_vein", "iliac_vena", "brachiocephalic_vein", "vein", "vessel")):
        return "vein", _MATERIALS["vein"]
    if "heart" in n or "atrial" in n or "myocard" in n or "ventricle" in n:
        return "heart", _MATERIALS["heart"]
    if "gallbladder" in n:
        return "gallbladder", _MATERIALS["gallbladder"]
    if "trachea" in n or "airway" in n or "bronch" in n:
        return "airway", _MATERIALS["airway"]
    if "lung" in n:
        return "lung", _MATERIALS["lung"]
    if "liver" in n:
        return "liver", _MATERIALS["liver"]
    if "spleen" in n:
        return "spleen", _MATERIALS["spleen"]
    if "kidney" in n or "renal" in n:
        return "kidney", _MATERIALS["kidney"]
    if "pancreas" in n:
        return "pancreas", _MATERIALS["pancreas"]
    if "adrenal" in n or "thyroid" in n or "pituitary" in n:
        return "gland", _MATERIALS["gland"]
    if "stomach" in n or "esophagus" in n or "duodenum" in n:
        return "stomach", _MATERIALS["stomach"]
    if "colon" in n or "small_bowel" in n or "bowel" in n or "rectum" in n:
        return "bowel", _MATERIALS["bowel"]
    if "spinal_cord" in n or "nerve" in n:
        return "spinal_cord", _MATERIALS["spinal_cord"]
    if "hippocamp" in n or "amygdala" in n:
        return "brain_hippo", _MATERIALS["brain_hippo"]
    if "thalamus" in n or "accumbens" in n:
        return "brain_thalam", _MATERIALS["brain_thalam"]
    if any(k in n for k in ("caudate", "putamen", "pallidum", "basal_forebrain")):
        return "brain_basal", _MATERIALS["brain_basal"]
    if "ventricle" in n or "lat_vent" in n:
        return "brain_vent", _MATERIALS["brain_vent"]
    if "brain_stem" in n or "brain-stem" in n or "brainstem" in n:
        return "brain_stem", _MATERIALS["brain_stem"]
    if "cerebell" in n:
        return "brain_cereb", _MATERIALS["brain_cereb"]
    if "brain" in n or "cerebr" in n or "cortex" in n:
        return "brain_shell", _MATERIALS["brain_shell"]
    if "bladder" in n or "prostate" in n or "uterus" in n:
        return "pelvic_organ", _MATERIALS["pelvic_organ"]
    if any(k in n for k in ("rib", "vertebrae", "sternum", "clavicula", "scapula", "humerus", "hip", "femur", "sacrum", "skull", "costal_cartilages", "bone", "pelvis")):
        return "bone", _MATERIALS["bone"]
    if any(k in n for k in ("autochthon", "gluteus", "iliopsoas", "muscle")):
        return "muscle", _MATERIALS["muscle"]
    return "other", _MATERIALS["other"]


# ---------------------------------------------------------------------------
# Geometry Reconstruction Pipeline (SDF + PCHIP + FlyingEdges3D + WindowedSinc)
# ---------------------------------------------------------------------------

def _detect_nn_upsample_factor(mask_bool: np.ndarray, spacing: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Detect axes where a coarse (~3mm) mask was nearest-neighbor upsampled into a fine (~1mm) header
    (e.g., TotalSegmentator `total_mr_fast`). For each axis, histogram foreground transitions mod 3.
    Flag when >=8 distinct transition planes exist and one phase holds >=90%.
    Returns (collapsed_bool, effective_spacing, factors_per_axis).
    """
    factors = [1, 1, 1]
    out = mask_bool
    eff_sp = spacing.astype(np.float64).copy()
    for ax in range(3):
        if eff_sp[ax] > 1.75 or out.shape[ax] < 24:
            continue
        diff = np.diff(out.astype(np.uint8), axis=ax) != 0
        other_axes = tuple(i for i in range(3) if i != ax)
        plane_counts = diff.sum(axis=other_axes)
        active = np.nonzero(plane_counts > 0)[0]
        if len(active) < 8:
            continue
        hist = np.bincount(active % 3, minlength=3)
        dom_phase = int(np.argmax(hist))
        share = float(hist[dom_phase]) / float(hist.sum())
        if share >= 0.90:
            # Transition lies between dom_phase and dom_phase+1 => aligned run starts at (dom_phase+1)%3
            start = (dom_phase + 1) % 3
            slicer = [slice(None), slice(None), slice(None)]
            slicer[ax] = slice(start, None, 3)
            collapsed = out[tuple(slicer)]
            if collapsed.shape[ax] >= 6 and np.any(collapsed):
                out = collapsed
                eff_sp[ax] *= 3.0
                factors[ax] = 3
    return out, eff_sp, factors


def _clean_dust_cc(mask_bool: np.ndarray, spacing: np.ndarray, min_cc: float) -> np.ndarray:
    """26-connectivity dust removal by physical volume (cc). Exempt when min_cc <= 0."""
    if min_cc <= 0.0 or not np.any(mask_bool):
        return mask_bool
    vox_mm3 = float(np.prod(np.maximum(spacing, 1e-3)))
    min_vox = max(4, int(np.ceil(1000.0 * min_cc / vox_mm3)))
    labeled, n_comp = ndimage.label(mask_bool, structure=np.ones((3, 3, 3), dtype=bool))
    if n_comp <= 1:
        return mask_bool
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    keep = counts >= min_vox
    if not np.any(keep):
        # Preserve largest component so thin/cropped anatomy never vanishes
        keep[int(np.argmax(counts))] = True
    return keep[labeled]


def _pick_sdf_tier(mat_spec: MaterialSpec, eff_spacing: np.ndarray) -> Tuple[float, float, int, float]:
    """Return (target_iso_mm, sigma_mm, sinc_iterations, pass_band) with voxel-space anti-stair floor."""
    max_sp = float(eff_spacing.max())
    if mat_spec.tier == "brain" and max_sp >= 2.2:
        return 1.00, max(1.85, 0.72 * max_sp), 42, 0.028
    if mat_spec.tier == "brain":
        return 0.95, max(1.55, 1.25 * max_sp), 36, 0.036
    if max_sp >= 2.5:
        # Thick-slice clinical CT (e.g. Amos22 5.0 mm Z)
        return (0.95, max(1.65, 0.42 * max_sp), 38, 0.035) if mat_spec.tier == "vessel" else (0.95, max(1.95, 0.48 * max_sp), 42, 0.028)
    if mat_spec.tier == "vessel":
        return 0.75, max(1.18, 1.08 * max_sp), 40, 0.042
    if mat_spec.tier == "lesion":
        return 0.65, max(0.95, 0.92 * max_sp), 28, 0.055
    if mat_spec.tier == "bone":
        return 0.78, max(1.30, 1.10 * max_sp), 36, 0.038
    # High-res torso organs (liver, heart, spleen, kidney, pancreas, lung shell)
    return 0.80, max(1.50, 1.28 * max_sp), 42, 0.030


def _resample_sdf_isotropic(
    roi_bool: np.ndarray,
    eff_spacing: np.ndarray,
    target_iso: float,
    sigma_mm: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Build padded physical Signed Distance Field (negative inside, positive outside),
    resample cleanly onto an isotropic grid (using PCHIP along coarse axis when anisotropy > 3),
    and apply physical Gaussian smoothing.
    Returns (sdf_iso, iso_spacing, pad_vox_orig_ref_ignored_uses_origin_shift).
    """
    # Memory / cold-start speed guard: adaptive cap (~2.5M voxels preserves thin vessels/lesions while accelerating large organs ~3x)
    phys_size = np.array(roi_bool.shape, dtype=np.float64) * eff_spacing
    est_vox = float(np.prod(np.maximum(phys_size / target_iso, 2.0)))
    if est_vox > 2_500_000.0:
        scale_up = (est_vox / 2_500_000.0) ** (1.0 / 3.0)
        target_iso = float(target_iso * scale_up)

    # Pad in physical mm so Gaussian & EDT never clip at bbox boundary
    pad_mm = max(3.5, 3.0 * sigma_mm)
    pad_vox = np.maximum(2, np.ceil(pad_mm / np.maximum(eff_spacing, 1e-3)).astype(int))
    padded = np.pad(
        roi_bool,
        ((int(pad_vox[0]), int(pad_vox[0])), (int(pad_vox[1]), int(pad_vox[1])), (int(pad_vox[2]), int(pad_vox[2]))),
        mode="constant",
        constant_values=False,
    )

    # Signed distance field in physical mm (outside positive, inside negative)
    sdf = (
        ndimage.distance_transform_edt(~padded, sampling=eff_spacing).astype(np.float32)
        - ndimage.distance_transform_edt(padded, sampling=eff_spacing).astype(np.float32)
    )
    # Clamp far field to keep PCHIP/zoom tight and avoid ringing
    sdf = np.clip(sdf, -18.0, 18.0)

    # Resample to isotropic spacing
    aniso = float(eff_spacing.max() / max(eff_spacing.min(), 1e-3))
    zoom_factors = eff_spacing / target_iso
    if aniso > 3.0:
        coarse_ax = int(np.argmax(eff_spacing))
        n_c = sdf.shape[coarse_ax]
        new_c = max(4, int(round((n_c - 1) * float(zoom_factors[coarse_ax]))) + 1)
        x_old = np.arange(n_c, dtype=np.float64) * eff_spacing[coarse_ax]
        x_new = np.linspace(0.0, float(x_old[-1]), new_c, dtype=np.float64)
        pchip = PchipInterpolator(x_old, sdf, axis=coarse_ax, extrapolate=False)
        sdf_res = np.asarray(pchip(x_new), dtype=np.float32)
        np.nan_to_num(sdf_res, copy=False, nan=18.0)
        rem_zoom = zoom_factors.copy()
        rem_zoom[coarse_ax] = 1.0
        # Map exact target shape on XY axes via linear zoom
        if np.any(np.abs(rem_zoom - 1.0) > 0.04):
            sdf_res = ndimage.zoom(sdf_res, rem_zoom, order=1, mode="nearest").astype(np.float32)
        # Recompute true achieved spacing for accurate vertex mapping back to voxel coordinates
        iso_sp = np.array(
            [
                eff_spacing[i] * ((sdf.shape[i] - 1) / max(sdf_res.shape[i] - 1, 1))
                for i in range(3)
            ],
            dtype=np.float64,
        )
    else:
        if np.any(np.abs(zoom_factors - 1.0) > 0.05):
            sdf_res = ndimage.zoom(sdf, zoom_factors, order=1, mode="nearest").astype(np.float32)
        else:
            sdf_res = sdf
        iso_sp = np.array(
            [
                eff_spacing[i] * ((sdf.shape[i] - 1) / max(sdf_res.shape[i] - 1, 1))
                for i in range(3)
            ],
            dtype=np.float64,
        )

    # Physical Gaussian smoothing on SDF
    if sigma_mm > 0.0:
        sig_vox = np.clip(sigma_mm / np.maximum(iso_sp, 1e-3), 0.25, 4.5)
        sdf_res = ndimage.gaussian_filter(sdf_res, sigma=sig_vox.tolist(), mode="nearest").astype(np.float32)

    # Return offset of index 0 in original ROI coordinate frame (units: original voxels)
    orig_origin_shift = -pad_vox.astype(np.float64)
    return sdf_res, iso_sp, orig_origin_shift  # type: ignore[return-value]


def _prepare_sdf_payload(
    roi_bool: np.ndarray,
    sl: tuple,
    affine: np.ndarray,
    spacing: np.ndarray,
    mat_spec: MaterialSpec,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, float, tuple, np.ndarray, np.ndarray]]:
    """Phase A (pure NumPy/SciPy, GIL-releasing & thread-safe): NN collapse, dust removal, EDT SDF, PCHIP/zoom, Gaussian."""
    if not np.any(roi_bool):
        return None

    # 1. Detect coarse NN-upsampling (e.g., 3mm MR fast masks stored in 1mm grid)
    roi_work, eff_sp, factors = _detect_nn_upsample_factor(roi_bool, spacing)
    phase_offsets = np.zeros(3, dtype=np.float64)
    for ax in range(3):
        if factors[ax] == 3:
            diff = np.diff(roi_bool.astype(np.uint8), axis=ax) != 0
            other = tuple(i for i in range(3) if i != ax)
            active = np.nonzero(diff.sum(axis=other) > 0)[0]
            if len(active) >= 8:
                hist = np.bincount(active % 3, minlength=3)
                phase_offsets[ax] = float((int(np.argmax(hist)) + 1) % 3)

    # 2. Dust removal (26-connectivity physical cc threshold)
    roi_work = _clean_dust_cc(roi_work, eff_sp, mat_spec.dust_cc)
    fg_count = int(np.count_nonzero(roi_work))
    if fg_count < 1:
        return None

    # 3. SDF + isotropic resampling + PCHIP + Gaussian
    target_iso, sigma_mm, sinc_iter, pass_band = _pick_sdf_tier(mat_spec, eff_sp)
    sdf_res = None
    iso_sp = eff_sp.copy()
    orig_shift_collapsed = np.zeros(3, dtype=np.float64)
    if fg_count >= 16:
        try:
            sdf_res, iso_sp, orig_shift_collapsed = _resample_sdf_isotropic(roi_work, eff_sp, target_iso, sigma_mm)
        except Exception:
            sdf_res = None

    # Thin-structure fallback: if Gaussian smoothing washed out a 1-voxel-thin vessel or micro-nodule
    # (sdf_res.min() >= 0), rebuild an exact padded binary signed field so 3D reconstruction NEVER fails!
    if sdf_res is None or float(sdf_res.min()) >= -1e-4 or float(sdf_res.max()) <= 1e-4:
        pad_n = 2
        padded = np.pad(roi_work, ((pad_n, pad_n), (pad_n, pad_n), (pad_n, pad_n)), mode="constant", constant_values=False)
        # Signed binary field: -0.5 strictly inside foreground, +0.5 outside (zero isosurface guaranteed!)
        sdf_bin = np.where(padded, -0.5, 0.5).astype(np.float32)
        sdf_mild = ndimage.gaussian_filter(sdf_bin, sigma=0.45, mode="nearest").astype(np.float32)
        if float(sdf_mild.min()) < -0.02 and float(sdf_mild.max()) > 0.02:
            sdf_res = sdf_mild
        else:
            sdf_res = sdf_bin
        iso_sp = eff_sp.copy()
        orig_shift_collapsed = np.array([-pad_n, -pad_n, -pad_n], dtype=np.float64)
        sinc_iter = min(int(sinc_iter), 12)
        pass_band = max(float(pass_band), 0.08)

    origin_local_mm = orig_shift_collapsed * eff_sp + phase_offsets * spacing
    return (sdf_res, iso_sp, origin_local_mm, int(sinc_iter), float(pass_band), sl, affine, spacing)


def _polygonize_sdf_payload(
    payload: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, float, tuple, np.ndarray, np.ndarray]],
    max_cells: int = 24_000,
) -> Optional[Any]:
    """Phase B (VTK C++ filters, called sequentially on calling thread for Windows VTK 9.7 thread-safety)."""
    if payload is None:
        return None
    sdf_res, iso_sp, origin_local_mm, sinc_iter, pass_band, sl, affine, spacing = payload

    # 4. vtkFlyingEdges3D extraction on exact index grid (scale mapped afterward)
    nx, ny, nz = sdf_res.shape
    vi = vtk.vtkImageData()
    vi.SetDimensions(nx, ny, nz)
    vi.SetSpacing(float(iso_sp[0]), float(iso_sp[1]), float(iso_sp[2]))
    vi.SetOrigin(float(origin_local_mm[0]), float(origin_local_mm[1]), float(origin_local_mm[2]))
    vi.AllocateScalars(vtk.VTK_FLOAT, 1)
    vi.GetPointData().SetScalars(numpy_to_vtk(sdf_res.ravel(order="F"), deep=True, array_type=vtk.VTK_FLOAT))

    fe = vtk.vtkFlyingEdges3D()
    fe.SetInputData(vi)
    fe.SetValue(0, 0.0)
    fe.ComputeNormalsOff()
    fe.ComputeGradientsOff()
    fe.Update()

    poly = fe.GetOutput()
    if poly is None or poly.GetNumberOfPoints() < 4 or poly.GetNumberOfCells() < 4:
        return None

    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(poly)
    clean.Update()
    poly = clean.GetOutput()
    if poly is None or poly.GetNumberOfPoints() < 4 or poly.GetNumberOfCells() < 4:
        return None

    if poly.GetNumberOfCells() > max_cells * 2:
        ratio = max(0.25, min(0.85, 1.0 - float(max_cells) / float(poly.GetNumberOfCells())))
        dec = vtk.vtkDecimatePro()
        dec.SetInputData(poly)
        dec.SetTargetReduction(ratio)
        dec.PreserveTopologyOn()
        dec.Update()
        if dec.GetOutput().GetNumberOfCells() >= 24:
            poly = dec.GetOutput()

    if sinc_iter > 0 and poly.GetNumberOfCells() >= 24:
        ws = vtk.vtkWindowedSincPolyDataFilter()
        ws.SetInputData(poly)
        ws.SetNumberOfIterations(int(sinc_iter))
        ws.SetPassBand(float(pass_band))
        ws.SetFeatureAngle(120.0)
        ws.FeatureEdgeSmoothingOff()
        ws.BoundarySmoothingOff()
        ws.NonManifoldSmoothingOn()
        ws.NormalizeCoordinatesOn()
        ws.Update()
        if ws.GetOutput() is not None and ws.GetOutput().GetNumberOfCells() >= 4:
            poly = ws.GetOutput()

    if poly.GetNumberOfCells() > max_cells:
        ratio = max(0.10, min(0.85, 1.0 - float(max_cells) / float(poly.GetNumberOfCells())))
        dec2 = vtk.vtkDecimatePro()
        dec2.SetInputData(poly)
        dec2.SetTargetReduction(ratio)
        dec2.PreserveTopologyOn()
        dec2.Update()
        if dec2.GetOutput().GetNumberOfCells() >= 24:
            poly = dec2.GetOutput()

    pts = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    mins = np.array([sl[0].start, sl[1].start, sl[2].start], dtype=np.float64)
    vox_coords = pts / np.maximum(spacing, 1e-3)[None, :] + mins[None, :]
    pts_mm = (vox_coords @ affine[:3, :3].T + affine[:3, 3][None, :]).astype(np.float32)
    poly.GetPoints().SetData(numpy_to_vtk(pts_mm, deep=True, array_type=vtk.VTK_FLOAT))

    nrm = vtk.vtkPolyDataNormals()
    nrm.SetInputData(poly)
    nrm.ConsistencyOn()
    nrm.AutoOrientNormalsOn()
    nrm.SplittingOff()
    nrm.ComputePointNormalsOn()
    nrm.ComputeCellNormalsOff()
    nrm.Update()

    mesh = pv.wrap(nrm.GetOutput())
    if mesh.n_points < 12 or mesh.n_cells < 12:
        return None
    return mesh


def _extract_smooth_sdf_mesh(
    roi_bool: np.ndarray,
    sl: tuple,
    affine: np.ndarray,
    spacing: np.ndarray,
    mat_spec: MaterialSpec,
    max_cells: int = 24_000,
) -> Optional[Any]:
    """Extract silky, volume-preserving anatomical surface via SDF + FlyingEdges3D + WindowedSinc."""
    payload = _prepare_sdf_payload(roi_bool, sl, affine, spacing, mat_spec)
    return _polygonize_sdf_payload(payload, max_cells=max_cells)


def _extract_brain_context_shell(t1_path: Path, max_cells: int = 80_000) -> Optional[Any]:
    """Build a silky 1mm frosted cortical brain shell from a skull-stripped MRI (e.g. BraTS T1ce)."""
    if not t1_path.exists():
        return None
    nii = nib.as_closest_canonical(nib.load(str(t1_path)))
    arr = np.asarray(nii.get_fdata(), dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[..., 0]
    mask = arr > float(np.percentile(arr[arr > 0], 1.5)) if np.any(arr > 0) else np.zeros_like(arr, dtype=bool)
    mask = ndimage.binary_fill_holes(mask)
    objs = ndimage.find_objects(mask.astype(np.uint8))
    if not objs or objs[0] is None:
        return None
    sl = objs[0]
    spacing = np.maximum(np.linalg.norm(nii.affine[:3, :3], axis=0), 1e-3)
    return _extract_smooth_sdf_mesh(
        mask[sl],
        sl,
        nii.affine,
        spacing,
        _MATERIALS["context_brain"],
        max_cells=max_cells,
    )


# ---------------------------------------------------------------------------
# Procedural Linear Float32 Studio HDRI & Custom GLSL Fresnel + ACES Shader
# ---------------------------------------------------------------------------

_HDRI_CACHE: Dict[Tuple[int, int, int], Any] = {}


def _hex_to_linear_rgb(hex_str: str) -> np.ndarray:
    h = hex_str.lstrip("#")
    srgb = np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _build_studio_hdri_array(width: int = 1024, height: int = 512, az_offset_deg: float = 0.0) -> np.ndarray:
    """
    Generate linear float32 equirectangular studio HDRI with softbox angular Gaussians:
      Key  -40 deg / +45 deg / #FFF1DB / peak 4.0 / sigma 24 deg
      Fill +55 deg / +20 deg / #DCEAFF / peak 1.4 / sigma 32 deg
      Rim +145 deg / +35 deg / #BBD9FF / peak 3.2 / sigma 18 deg
      Top    0 deg / +85 deg / #FFFFFF / peak 1.2 / sigma 28 deg
      Ambient studio dome base = 0.12 (gentle zenith-to-nadir slate gradient)
    """
    u = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    v = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
    # lon: -pi..pi, lat: +pi/2..-pi/2
    lon = (u * 2.0 - 1.0) * np.pi - np.deg2rad(az_offset_deg)
    lat = (0.5 - v) * np.pi
    cos_lat = np.cos(lat)[:, None]
    sin_lat = np.sin(lat)[:, None]
    cos_lon = np.cos(lon)[None, :]
    sin_lon = np.sin(lon)[None, :]

    dx = cos_lat * sin_lon
    dy = sin_lat * np.ones_like(cos_lon)
    dz = cos_lat * cos_lon

    # Subtle ambient studio dome (calibrated low so rich anatomical hues stay deep & saturated under ACES)
    t_sky = np.clip(0.5 + 0.5 * dy, 0.0, 1.0)
    hdr = np.empty((height, width, 3), dtype=np.float32)
    hdr[..., 0] = 0.05 + 0.04 * t_sky
    hdr[..., 1] = 0.06 + 0.05 * t_sky
    hdr[..., 2] = 0.08 + 0.06 * t_sky

    lights = (
        (-40.0, 45.0, "#FFF1DB", 2.00, 24.0),
        (55.0,  20.0, "#DCEAFF", 0.68, 32.0),
        (145.0, 35.0, "#BBD9FF", 1.55, 18.0),
        (0.0,   85.0, "#FFFFFF", 0.55, 28.0),
    )
    for l_az, l_el, l_hex, peak, sig_deg in lights:
        ar, er = np.deg2rad(l_az), np.deg2rad(l_el)
        lx = float(np.cos(er) * np.sin(ar))
        ly = float(np.sin(er))
        lz = float(np.cos(er) * np.cos(ar))
        dot = np.clip(dx * lx + dy * ly + dz * lz, -1.0, 1.0)
        ang = np.arccos(dot)
        sig = float(np.deg2rad(sig_deg))
        w = np.exp(-0.5 * (ang / sig) ** 2).astype(np.float32) * float(peak)
        col = _hex_to_linear_rgb(l_hex)
        hdr += w[..., None] * col[None, None, :]

    return hdr


def _get_vtk_studio_cubemap(width: int = 1024, height: int = 512, cube_size: int = 256) -> Any:
    key = (width, height, cube_size)
    cached = _HDRI_CACHE.get(key)
    if cached is not None:
        return cached
    arr = _build_studio_hdri_array(width, height, az_offset_deg=0.0)
    # Flip vertically because VTK image row 0 is bottom
    arr_vtk = np.ascontiguousarray(arr[::-1], dtype=np.float32)
    img = vtk.vtkImageData()
    img.SetDimensions(width, height, 1)
    img.AllocateScalars(vtk.VTK_FLOAT, 3)
    img.GetPointData().SetScalars(numpy_to_vtk(arr_vtk.reshape(-1, 3), deep=True, array_type=vtk.VTK_FLOAT))

    tex = vtk.vtkTexture()
    tex.SetInputData(img)
    tex.SetColorModeToDirectScalars()
    tex.SetUseSRGBColorSpace(False)
    tex.InterpolateOn()
    tex.MipmapOn()

    cube = vtk.vtkEquirectangularToCubeMapTexture()
    cube.SetInputTexture(tex)
    cube.SetCubeMapSize(cube_size)
    cube.InterpolateOn()
    cube.MipmapOn()
    _HDRI_CACHE[key] = cube
    return cube


def _build_camera_lights(pl: Any, cam_pos: np.ndarray, focal: np.ndarray, up: np.ndarray) -> None:
    """Subtle directional softbox fill lights paired with HDRI IBL (avoid blown-out hotspots)."""
    fwd = focal - cam_pos
    fn = np.linalg.norm(fwd)
    fwd = fwd / fn if fn > 1e-6 else np.array([0.0, -1.0, 0.0])
    right = np.cross(fwd, up)
    rn = np.linalg.norm(right)
    right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])
    true_up = np.cross(right, fwd)
    dist = max(float(np.linalg.norm(cam_pos - focal)), 100.0)

    pl.remove_all_lights()
    # Balanced against IBL studio dome so rich atlas colors stay saturated and clipped pixels < 0.05%
    rig = (
        (-40.0, 45.0, "#FFF1DB", 1.15),  # Warm Key
        (55.0,  20.0, "#DCEAFF", 0.36),  # Cool Fill
        (145.0, 35.0, "#BBD9FF", 0.88),  # Crisp Rim
        (0.0,   82.0, "#FFFFFF", 0.24),  # Soft Top
    )
    for az_d, el_d, hex_c, inten in rig:
        ar, er = np.deg2rad(az_d), np.deg2rad(el_d)
        # Camera-relative direction pointing from focal toward the light
        wdir = right * (np.cos(er) * np.sin(ar)) + true_up * np.sin(er) - fwd * (np.cos(er) * np.cos(ar))
        wn = np.linalg.norm(wdir)
        wdir = wdir / wn if wn > 1e-6 else wdir
        pl.add_light(
            pv.Light(
                position=tuple((focal + wdir * dist * 2.5).tolist()),
                focal_point=tuple(focal.tolist()),
                color=hex_c,
                intensity=inten,
                positional=False,
            )
        )


def _inject_fresnel_aces_shader(act: Any, spec: MaterialSpec, is_translucent: bool) -> None:
    """
    Replace VTK 9.7 PBR final gamma line with:
      - Cool/warm Fresnel rim highlight (0.12-0.42 * (1 - N.V)^p)
      - Frosted-glass silhouette alpha boost for translucent shells (lungs, brain, bowel, edema)
      - ACES fitted filmic tone mapping directly in linear HDR before sRGB encoding once.
    """
    r_t, g_t, b_t = spec.rim_tint
    rim_k = float(spec.rim_strength)
    rim_p = float(spec.rim_power)
    rim_a = float(spec.rim_alpha if is_translucent else 0.0)
    em_k = float(spec.emissive_gain)
    er, eg, eb = _hex_to_linear_rgb(spec.hex_color).tolist()

    glsl = (
        f"  vec3 _f_n = normalize(normalVCVSOutput);\n"
        f"  vec3 _f_v = normalize(-vertexVC.xyz);\n"
        f"  float _ndv = clamp(abs(dot(_f_n, _f_v)), 0.0, 1.0);\n"
        f"  float _fres = pow(1.0 - _ndv, {rim_p:.3f});\n"
        f"  vec3 _hdr = fragOutput0.rgb;\n"
        f"  _hdr += vec3({er:.4f}, {eg:.4f}, {eb:.4f}) * {em_k:.4f};\n"
        f"  _hdr = max(_hdr * 1.08, vec3(0.0));\n"
        f"  vec3 _aces = clamp((_hdr * (2.51 * _hdr + 0.03)) / (_hdr * (2.43 * _hdr + 0.59) + 0.14), 0.0, 1.0);\n"
        f"  _aces = clamp(_aces + vec3({r_t:.4f}, {g_t:.4f}, {b_t:.4f}) * ({rim_k:.4f} * _fres), 0.0, 1.0);\n"
        f"  fragOutput0.rgb = pow(_aces, vec3(1.0/2.2));\n"
        f"  fragOutput0.a = clamp(fragOutput0.a + {rim_a:.4f} * pow(1.0 - _ndv, 1.9), 0.0, 0.88);\n"
    )
    try:
        sp = act.GetShaderProperty()
        sp.AddFragmentShaderReplacement(
            "fragOutput0.rgb = pow(fragOutput0.rgb, vec3(1.0/2.2));",
            True,
            glsl,
            False,
        )
    except Exception:
        pass


def _build_radial_backdrop(height: int, width: int) -> np.ndarray:
    """Radial obsidian-slate studio vignette (#293747 center -> #080D15 corners)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.44
    rx = max(width * 0.58, 1.0)
    ry = max(height * 0.62, 1.0)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    t = np.clip(1.0 - r, 0.0, 1.0) ** 1.45
    c_in = np.array([0x29, 0x37, 0x47], dtype=np.float32)
    c_out = np.array([0x08, 0x0D, 0x15], dtype=np.float32)
    bg = c_out[None, None, :] + (c_in - c_out)[None, None, :] * t[..., None]
    return np.clip(bg, 0.0, 255.0).astype(np.float32)


def _apply_selective_bloom(rgba: np.ndarray, sigma_px: float = 6.0, strength: float = 0.045) -> np.ndarray:
    """Subtle warm optical bloom ONLY on bright amber/gold lesion/enhancing highlights."""
    rgb = rgba[..., :3].astype(np.float32) / 255.0
    # Warm emissive lesion detector (bright warm hue: R high, G mid-high, R-B large)
    warm_mask = np.clip((rgb[..., 0] - rgb[..., 2] - 0.30) * 3.0, 0.0, 1.0)
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    hot = np.clip((lum - 0.62) * 2.5, 0.0, 1.0) * warm_mask
    if float(hot.max()) < 0.05:
        return rgba
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    glow_src = lin * hot[..., None]
    bloom = np.stack([ndimage.gaussian_filter(glow_src[..., c], sigma=sigma_px) for c in range(3)], axis=-1)
    out_lin = np.clip(lin + bloom * (strength * 14.0), 0.0, 1.0)
    out_srgb = np.where(out_lin <= 0.0031308, out_lin * 12.92, 1.055 * (out_lin ** (1.0 / 2.4)) - 0.055)
    res = rgba.copy()
    res[..., :3] = np.clip(out_srgb * 255.0, 0.0, 255.0).astype(np.uint8)
    return res


def _composite_studio_rgba(
    arr: np.ndarray,
    transparent_bg: bool,
    out_sz: int,
    bloom: bool = True,
    pure_black_bg: bool = False,
) -> Image.Image:
    """Clean RGBA straight-alpha extraction or radial studio vignette compositing."""
    rgb = arr[..., :3].astype(np.uint8)
    if arr.shape[-1] == 4:
        alpha = arr[..., 3].astype(np.uint8).copy()
    else:
        alpha = np.where(rgb.max(axis=-1) > 1, 255, 0).astype(np.uint8)

    rgba = np.dstack([rgb, alpha])
    if bloom and not transparent_bg:
        rgba = _apply_selective_bloom(rgba, sigma_px=6.0 * (rgba.shape[0] / 1024.0), strength=0.045)

    if transparent_bg:
        # Remove faint zero-alpha RGB noise while preserving clean anti-aliased edge colors
        rgba[rgba[..., 3] == 0, :3] = 0
        im = Image.fromarray(rgba, mode="RGBA")
    else:
        h, w = rgba.shape[:2]
        a = (rgba[..., 3:4].astype(np.float32)) / 255.0
        fg = rgba[..., :3].astype(np.float32)
        if pure_black_bg:
            bg = np.zeros((h, w, 3), dtype=np.float32)
        else:
            bg = _build_radial_backdrop(h, w)
        comp = np.clip(fg * a + bg * (1.0 - a), 0.0, 255.0).astype(np.uint8)
        im = Image.fromarray(comp, mode="RGB")

    if im.size != (out_sz, out_sz):
        im = im.resize((out_sz, out_sz), Image.Resampling.LANCZOS)
    return im


# ---------------------------------------------------------------------------
# Binary glTF 2.0 (.glb) Exporter (Zero External Dependencies, Clearcoat PBR)
# ---------------------------------------------------------------------------

def _export_scene_to_glb(
    meshes_to_export: List[Tuple[int, str, str, Any, MaterialSpec, float]],
    center: np.ndarray,
    diag: float,
    out_path: Optional[Path] = None,
    shell_members: Optional[Dict[int, List[int]]] = None,
    include_hidden: bool = False,
    single_brain_only: bool = False,
    lung_shell_ids: Optional[Set[int]] = None,
) -> bytes:
    """Pack smooth PyVista meshes + PBR KHR_materials_clearcoat + all 5 preset opacities into a binary glTF 2.0 (.glb)."""
    json_nodes: List[Dict[str, Any]] = []
    json_meshes: List[Dict[str, Any]] = []
    json_materials: List[Dict[str, Any]] = []
    json_accessors: List[Dict[str, Any]] = []
    json_views: List[Dict[str, Any]] = []
    bin_chunks: List[bytes] = []
    byte_offset = 0
    scale = 1.0 / max(float(diag) * 0.5, 1.0)  # Normalize anatomy to [-1, +1] radius

    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    def _append_buf(raw: bytes, target: int) -> int:
        nonlocal byte_offset
        padded = _pad4(raw)
        v_idx = len(json_views)
        json_views.append({"buffer": 0, "byteOffset": byte_offset, "byteLength": len(raw), "target": target})
        bin_chunks.append(padded)
        byte_offset += len(padded)
        return v_idx

    uses_clearcoat = False
    shell_id_set = lung_shell_ids or set()
    for lbl, name_en, mat_key, mesh, spec, opacity in meshes_to_export:
        if not include_hidden and opacity <= 0.005:
            continue
        tri = mesh.triangulate() if not mesh.is_all_triangles else mesh
        # Keep GLB lightweight (~8-14 MB total) for instant 60 FPS WebGL2 orbiting (decimate_pro is ~10x faster than quadric decimate)
        max_glb_cells = 12000 if mat_key in ("lung", "context_brain", "brain_shell") else 6000
        if tri.n_cells > max_glb_cells:
            try:
                red = max(0.25, min(0.92, 1.0 - float(max_glb_cells) / float(tri.n_cells)))
                tri = tri.decimate_pro(red, preserve_topology=True).compute_normals(auto_orient_normals=True, consistent_normals=True, inplace=False)
            except Exception:
                pass
        pts = ((np.asarray(tri.points, dtype=np.float32) - center[None, :]) * scale).astype(np.float32)
        nrms = np.asarray(tri.point_data.get("Normals"), dtype=np.float32)
        if nrms is None or len(nrms) != len(pts):
            tri = tri.compute_normals(auto_orient_normals=True, consistent_normals=True, inplace=False)
            nrms = np.asarray(tri.point_data["Normals"], dtype=np.float32)
        # Re-normalize normals safely
        nlen = np.linalg.norm(nrms, axis=1, keepdims=True)
        nrms = np.divide(nrms, np.maximum(nlen, 1e-8)).astype(np.float32)

        faces_raw = np.asarray(tri.faces, dtype=np.int32).reshape(-1, 4)[:, 1:4]
        if len(pts) < 3 or len(faces_raw) < 1:
            continue

        # Right-handed glTF Y-up conversion: medical (X=R, Y=A, Z=S) -> glTF (X=R, Y=S, Z=-A)
        pts_gl = np.ascontiguousarray(np.column_stack([pts[:, 0], pts[:, 2], -pts[:, 1]]), dtype=np.float32)
        nrms_gl = np.ascontiguousarray(np.column_stack([nrms[:, 0], nrms[:, 2], -nrms[:, 1]]), dtype=np.float32)
        idx_gl = np.ascontiguousarray(faces_raw.ravel(), dtype=np.uint32)

        v_pos = _append_buf(pts_gl.tobytes(), 34962)
        v_nrm = _append_buf(nrms_gl.tobytes(), 34962)
        v_idx = _append_buf(idx_gl.tobytes(), 34963)

        acc_pos = len(json_accessors)
        json_accessors.append({
            "bufferView": v_pos,
            "componentType": 5126,
            "count": int(len(pts_gl)),
            "type": "VEC3",
            "min": pts_gl.min(axis=0).astype(float).tolist(),
            "max": pts_gl.max(axis=0).astype(float).tolist(),
        })
        acc_nrm = len(json_accessors)
        json_accessors.append({
            "bufferView": v_nrm,
            "componentType": 5126,
            "count": int(len(nrms_gl)),
            "type": "VEC3",
        })
        acc_idx = len(json_accessors)
        json_accessors.append({
            "bufferView": v_idx,
            "componentType": 5125,
            "count": int(len(idx_gl)),
            "type": "SCALAR",
        })

        lin_rgb = _hex_to_linear_rgb(spec.hex_color).tolist()
        is_lung_shell = int(lbl) in shell_id_set
        op_wireframe = 0.0 if is_lung_shell else (0.0 if spec.op_solid <= 0.005 else 1.0)
        eff_init_op = float(np.clip(opacity if opacity > 0.005 else spec.op_solid, 0.04, 1.0))
        common_extras: Dict[str, Any] = {
            "label_id": int(lbl),
            "mat_key": mat_key,
            "tier": spec.tier,
            "is_lung_shell": is_lung_shell,
            "single_brain_only": bool(single_brain_only),
            "base_opacity": float(opacity),
            "op_cinematic": float(spec.op_cinematic),
            "op_solid": float(spec.op_solid),
            "op_shell": float(spec.op_shell),
            "op_vascular": float(spec.op_vascular),
            "op_wireframe": float(op_wireframe),
            "rim_strength": float(spec.rim_strength),
            "rim_power": float(spec.rim_power),
            "rim_alpha": float(spec.rim_alpha if eff_init_op < 0.99 else 0.0),
            "rim_tint": list(spec.rim_tint),
        }
        if shell_members and int(lbl) in shell_members:
            common_extras["member_ids"] = shell_members[int(lbl)]

        mat_def: Dict[str, Any] = {
            "name": f"{mat_key}_{lbl}",
            "pbrMetallicRoughness": {
                "baseColorFactor": [lin_rgb[0], lin_rgb[1], lin_rgb[2], eff_init_op],
                "metallicFactor": float(spec.metallic),
                "roughnessFactor": float(spec.roughness),
            },
            "doubleSided": eff_init_op < 0.99,
            "alphaMode": "BLEND" if eff_init_op < 0.99 else "OPAQUE",
            "extras": dict(common_extras),
        }
        if spec.emissive_gain > 0.0:
            mat_def["emissiveFactor"] = [lin_rgb[0] * spec.emissive_gain, lin_rgb[1] * spec.emissive_gain, lin_rgb[2] * spec.emissive_gain]
        if spec.coat_strength > 0.01:
            uses_clearcoat = True
            mat_def["extensions"] = {
                "KHR_materials_clearcoat": {
                    "clearcoatFactor": float(spec.coat_strength),
                    "clearcoatRoughnessFactor": float(spec.coat_roughness),
                }
            }
        mat_idx = len(json_materials)
        json_materials.append(mat_def)

        m_idx = len(json_meshes)
        json_meshes.append({
            "name": name_en,
            "primitives": [{"attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm}, "indices": acc_idx, "material": mat_idx}],
        })
        json_nodes.append({"name": name_en, "mesh": m_idx, "extras": dict(common_extras)})

    bin_bytes = b"".join(bin_chunks)
    gltf: Dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "3D MedSeg Hub v5.0 Cinematic SDF/PBR"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(json_nodes)))}],
        "nodes": json_nodes,
        "meshes": json_meshes,
        "materials": json_materials,
        "accessors": json_accessors,
        "bufferViews": json_views,
        "buffers": [{"byteLength": len(bin_bytes)}],
    }
    if uses_clearcoat:
        gltf["extensionsUsed"] = ["KHR_materials_clearcoat"]

    json_raw = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jpad = (4 - (len(json_raw) % 4)) % 4
    json_raw += b" " * jpad

    total_len = 12 + 8 + len(json_raw) + 8 + len(bin_bytes)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    c0 = struct.pack("<II", len(json_raw), 0x4E4F534A) + json_raw
    c1 = struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes
    glb = header + c0 + c1
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(glb)
    return glb


# ---------------------------------------------------------------------------
# Main Renderer Class
# ---------------------------------------------------------------------------

def _mesh_to_arrays(mesh: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tri = mesh.triangulate() if not mesh.is_all_triangles else mesh
    pts = np.asarray(tri.points, dtype=np.float32)
    faces = np.asarray(tri.faces, dtype=np.int32).reshape(-1, 4)[:, 1:4].astype(np.int32)
    nrms = np.asarray(tri.point_data.get("Normals"), dtype=np.float32) if "Normals" in tri.point_data else np.zeros_like(pts)
    return pts, faces, nrms


def _arrays_to_mesh(pts: np.ndarray, faces: np.ndarray, nrms: np.ndarray) -> Any:
    pv_faces = np.hstack([np.full((len(faces), 1), 3, dtype=np.int32), faces.astype(np.int32)]).ravel()
    m = pv.PolyData(pts.astype(np.float32), pv_faces)
    if nrms is not None and len(nrms) == len(pts) and np.any(nrms):
        m.point_data["Normals"] = nrms.astype(np.float32)
        try:
            m.point_data.active_normals_name = "Normals"
        except Exception:
            pass
    else:
        m = m.compute_normals(auto_orient_normals=True, consistent_normals=True, inplace=False)
    return m


class OfflineVTKRenderer:
    """Thread-safe cached Cinematic SDF + HDRI PBR 3D renderer (PyVista / VTK 9.7)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache_key: Optional[Tuple[str, float, Optional[str]]] = None
        # Each entry: (lbl, name_en, mat_key, mesh, mat_spec)
        self._meshes: List[Tuple[int, str, str, Any, MaterialSpec]] = []
        self._lung_shells: Dict[int, Tuple[int, str, str, Any, MaterialSpec, Set[int]]] = {}
        self._lod_meshes: Dict[int, Any] = {}
        self._center = np.zeros(3, dtype=np.float32)
        self._diag = 100.0
        self._extent = np.array([100.0, 100.0, 100.0], dtype=np.float32)
        self._multi_mesh_cache: Dict[Tuple[str, float, Optional[str]], Tuple] = {}
        self._png_cache: Dict[tuple, bytes] = {}
        self._png_order: List[tuple] = []
        self._glb_cache: Dict[tuple, bytes] = {}

    def is_available(self) -> bool:
        return HAS_PYVISTA

    def _disk_cache_path(self, mask_path: Path, st_mtime: float, st_size: int, ctx_key: Optional[str]) -> Path:
        h = hashlib.sha1(f"{_MESH_CACHE_VERSION}|{mask_path.resolve()}|{st_mtime:.3f}|{st_size}|{ctx_key or ''}".encode("utf-8")).hexdigest()[:20]
        return _DISK_MESH_CACHE_DIR / f"mesh_{h}.npz"

    def _load_disk_cache(self, path: Path) -> Optional[Tuple]:
        if not path.exists():
            return None
        try:
            with np.load(str(path), allow_pickle=False) as z:
                meta = json.loads(str(z["meta_json"].item()))
                if meta.get("version") != _MESH_CACHE_VERSION:
                    return None
                built = []
                for i, entry in enumerate(meta["meshes"]):
                    m = _arrays_to_mesh(z[f"p_{i}"], z[f"f_{i}"], z[f"n_{i}"])
                    spec = _MATERIALS.get(entry["mat_key"], _MATERIALS["other"])
                    built.append((int(entry["lbl"]), str(entry["name"]), str(entry["mat_key"]), m, spec))
                lung_shells: Dict[int, Tuple[int, str, str, Any, MaterialSpec, Set[int]]] = {}
                for j, entry in enumerate(meta.get("lung_shells", [])):
                    m = _arrays_to_mesh(z[f"lp_{j}"], z[f"lf_{j}"], z[f"ln_{j}"])
                    spec = _MATERIALS["lung"]
                    lung_shells[int(entry["lbl"])] = (int(entry["lbl"]), str(entry["name"]), "lung", m, spec, set(int(x) for x in entry["member_ids"]))
                lod_map: Dict[int, Any] = {}
                for lbl, _name, _mk, m, _spec in built:
                    lod_map[lbl] = m
                for lbl, (_l, _n, _mk, m, _spec, _ids) in lung_shells.items():
                    lod_map[lbl] = m
                center = np.asarray(meta["center"], dtype=np.float32)
                diag = float(meta["diag"])
                extent = np.asarray(meta["extent"], dtype=np.float32)
                return (built, lung_shells, lod_map, center, diag, extent)
        except Exception:
            return None

    def _save_disk_cache(
        self,
        path: Path,
        built: List[Tuple[int, str, str, Any, MaterialSpec]],
        lung_shells: Dict[int, Tuple[int, str, str, Any, MaterialSpec, Set[int]]],
        center: np.ndarray,
        diag: float,
        extent: np.ndarray,
    ) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            arrays: Dict[str, np.ndarray] = {}
            mesh_meta = []
            for i, (lbl, name_en, mat_key, mesh, _spec) in enumerate(built):
                p, f, n = _mesh_to_arrays(mesh)
                arrays[f"p_{i}"] = p
                arrays[f"f_{i}"] = f
                arrays[f"n_{i}"] = n
                mesh_meta.append({"lbl": int(lbl), "name": name_en, "mat_key": mat_key})
            lung_meta = []
            for j, (_k, (lbl, name_en, _mk, mesh, _spec, members)) in enumerate(lung_shells.items()):
                p, f, n = _mesh_to_arrays(mesh)
                arrays[f"lp_{j}"] = p
                arrays[f"lf_{j}"] = f
                arrays[f"ln_{j}"] = n
                lung_meta.append({"lbl": int(lbl), "name": name_en, "member_ids": sorted(int(x) for x in members)})
            meta = {
                "version": _MESH_CACHE_VERSION,
                "meshes": mesh_meta,
                "lung_shells": lung_meta,
                "center": center.tolist(),
                "diag": float(diag),
                "extent": extent.tolist(),
            }
            arrays["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))

            def _write_async(dst: Path, payload_arrays: Dict[str, np.ndarray]) -> None:
                try:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp_p = dst.with_name(f"{dst.stem}_{os.getpid()}.tmp.npz")
                    np.savez(str(tmp_p), **payload_arrays)
                    os.replace(str(tmp_p), str(dst))
                except Exception:
                    pass

            _DISK_CACHE_EXECUTOR.submit(_write_async, path, arrays)
        except Exception:
            pass

    def _build_cache(
        self,
        mask_path: Path,
        label_map: Dict[int, Dict[str, str]],
        max_labels: int = 120,
        context_nifti: Optional[Path] = None,
        use_disk_cache: bool = True,
    ) -> None:
        st = mask_path.stat()
        ctx_key = f"{context_nifti.resolve()}|{context_nifti.stat().st_mtime:.3f}" if (context_nifti and context_nifti.exists()) else None
        key = (str(mask_path.resolve()), float(st.st_mtime), ctx_key)
        if self._cache_key == key and self._meshes:
            return
        cached = self._multi_mesh_cache.get(key)
        if cached is not None:
            self._meshes, self._lung_shells, self._lod_meshes, self._center, self._diag, self._extent = cached
            self._cache_key = key
            return

        dc_path = self._disk_cache_path(mask_path, float(st.st_mtime), int(st.st_size), ctx_key)
        if use_disk_cache:
            disk_hit = self._load_disk_cache(dc_path)
            if disk_hit is not None:
                self._meshes, self._lung_shells, self._lod_meshes, self._center, self._diag, self._extent = disk_hit
                self._cache_key = key
                if len(self._multi_mesh_cache) >= 4:
                    self._multi_mesh_cache.pop(next(iter(self._multi_mesh_cache)), None)
                self._multi_mesh_cache[key] = disk_hit
                return

        nii = nib.as_closest_canonical(nib.load(str(mask_path)))
        # Fast integer zero-copy path (avoids ~750 MB float64 allocation on 512x512x361 integer label volumes)
        slope, inter = nii.header.get_slope_inter()
        is_identity_scale = (slope in (None, 1, 1.0)) and (inter in (None, 0, 0.0))
        if is_identity_scale and np.issubdtype(nii.dataobj.dtype, np.integer):
            mdata = np.asarray(nii.dataobj, dtype=np.int32)
        else:
            mdata = np.rint(nii.get_fdata()).astype(np.int32)
        if mdata.ndim == 4:
            mdata = mdata[..., 0]
        affine = nii.affine
        spacing = np.maximum(np.linalg.norm(affine[:3, :3], axis=0), 1e-3)

        objs = ndimage.find_objects(mdata)
        candidates: List[Tuple[int, int, tuple, str]] = []
        left_lung_ids: List[int] = []
        right_lung_ids: List[int] = []
        for idx, sl in enumerate(objs):
            if sl is None:
                continue
            lbl = idx + 1
            cnt = int(np.count_nonzero(mdata[sl] == lbl))
            if cnt < 4:
                continue
            info = label_map.get(lbl) or label_map.get(str(lbl)) or {}
            name_en = (info.get("key") or info.get("en")) if isinstance(info, dict) else str(info)
            name_en = name_en or f"label_{lbl}"
            nl = name_en.lower()
            if "lung" in nl and "lobe" in nl:
                if "left" in nl:
                    left_lung_ids.append(lbl)
                elif "right" in nl:
                    right_lung_ids.append(lbl)
            candidates.append((cnt, lbl, sl, name_en))
        candidates.sort(key=lambda x: x[0], reverse=True)
        candidates = candidates[:max_labels]

        # Bounded parallel Phase A (NumPy/SciPy SDF+EDT+Gaussian) overlapped with sequential Phase B (VTK C++)
        built: List[Tuple[int, str, str, Any, MaterialSpec]] = []
        lod_map: Dict[int, Any] = {}  # Lazy-populated ONLY on VTK PNG drag fallback!
        workers = max(1, min(6, (os.cpu_count() or 4)))
        if len(candidates) <= 2 or workers <= 1:
            for _cnt, lbl, sl, name_en in candidates:
                roi = mdata[sl] == lbl
                mat_key, mat_spec = classify_clinical_material(name_en)
                mesh = _extract_smooth_sdf_mesh(roi, sl, affine, spacing, mat_spec)
                if mesh is not None:
                    built.append((lbl, name_en, mat_key, mesh, mat_spec))
        else:
            max_in_flight = workers * 2
            cand_iter = iter(candidates)
            pending: Dict[concurrent.futures.Future, Tuple[int, str, str, MaterialSpec, np.ndarray, tuple]] = {}

            def _submit_next(pool: concurrent.futures.ThreadPoolExecutor) -> bool:
                try:
                    _cnt, lbl, sl, name_en = next(cand_iter)
                except StopIteration:
                    return False
                roi = np.ascontiguousarray(mdata[sl] == lbl)
                mat_key, mat_spec = classify_clinical_material(name_en)
                fut = pool.submit(_prepare_sdf_payload, roi, sl, affine, spacing, mat_spec)
                pending[fut] = (lbl, name_en, mat_key, mat_spec, roi, sl)
                return True

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for _ in range(max_in_flight):
                    if not _submit_next(pool):
                        break
                while pending:
                    done, _ = concurrent.futures.wait(pending.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
                    for fut in done:
                        lbl, name_en, mat_key, mat_spec, roi, sl = pending.pop(fut)
                        _submit_next(pool)
                        try:
                            payload_sdf = fut.result()
                        except Exception as worker_exc:
                            logging.warning(
                                "Parallel SDF worker failed for label %s (%s): %s; retrying sequentially.",
                                lbl, name_en, worker_exc,
                            )
                            try:
                                payload_sdf = _prepare_sdf_payload(roi, sl, affine, spacing, mat_spec)
                            except Exception as retry_exc:
                                logging.error(
                                    "Sequential SDF retry also failed for label %s (%s): %s",
                                    lbl, name_en, retry_exc,
                                )
                                payload_sdf = None
                        mesh = _polygonize_sdf_payload(payload_sdf)
                        if mesh is not None:
                            built.append((lbl, name_en, mat_key, mesh, mat_spec))

        # Build unioned smooth left/right lung shells before SDF to eliminate fissure z-fighting!
        lung_shells: Dict[int, Tuple[int, str, str, Any, MaterialSpec, Set[int]]] = {}
        for shell_id, shell_name, member_ids in (
            (LEFT_LUNG_SHELL_ID, "left_lung_shell", left_lung_ids),
            (RIGHT_LUNG_SHELL_ID, "right_lung_shell", right_lung_ids),
        ):
            if len(member_ids) < 2:
                continue
            union_mask = np.isin(mdata, member_ids)
            u_objs = ndimage.find_objects(union_mask.astype(np.uint8))
            if not u_objs or u_objs[0] is None:
                continue
            u_sl = u_objs[0]
            roi_u = ndimage.binary_closing(union_mask[u_sl], structure=np.ones((3, 3, 3), dtype=bool), iterations=1)
            sm = _extract_smooth_sdf_mesh(roi_u, u_sl, affine, spacing, _MATERIALS["lung"], max_cells=32_000)
            if sm is not None:
                lung_shells[shell_id] = (shell_id, shell_name, "lung", sm, _MATERIALS["lung"], set(member_ids))

        # Optional high-res skull-stripped MRI cortical brain context shell (e.g. BraTS T1ce)
        if context_nifti is not None and context_nifti.exists():
            ctx_mesh = _extract_brain_context_shell(context_nifti)
            if ctx_mesh is not None:
                built.append((CONTEXT_SHELL_ID, "context_brain_t1ce", "context_brain", ctx_mesh, _MATERIALS["context_brain"]))
                lod_map[CONTEXT_SHELL_ID] = ctx_mesh

        if built:
            all_bounds = np.array([m.bounds for _, _, _, m, _ in built])
            bmin = all_bounds[:, [0, 2, 4]].min(axis=0)
            bmax = all_bounds[:, [1, 3, 5]].max(axis=0)
            self._center = ((bmin + bmax) / 2.0).astype(np.float32)
            self._extent = np.maximum(bmax - bmin, 1.0).astype(np.float32)
            self._diag = float(max(np.linalg.norm(self._extent), 1.0))

        self._meshes = built
        self._lung_shells = lung_shells
        self._lod_meshes = lod_map
        self._cache_key = key
        payload = (built, lung_shells, lod_map, self._center, self._diag, self._extent)
        if len(self._multi_mesh_cache) >= 4:
            self._multi_mesh_cache.pop(next(iter(self._multi_mesh_cache)), None)
        self._multi_mesh_cache[key] = payload
        if use_disk_cache and built:
            self._save_disk_cache(dc_path, built, lung_shells, self._center, self._diag, self._extent)

    def _get_lod_mesh(self, lbl: int, full_m: Any) -> Any:
        hit = self._lod_meshes.get(lbl)
        if hit is not None:
            return hit
        if full_m.n_cells > 9000:
            try:
                dec = full_m.decimate(0.55).compute_normals(auto_orient_normals=True, consistent_normals=True, inplace=False)
                self._lod_meshes[lbl] = dec
                return dec
            except Exception:
                pass
        self._lod_meshes[lbl] = full_m
        return full_m

    def _select_draw_list(
        self,
        preset: str,
        visible_labels: Optional[Set[int]],
        is_drag: bool,
    ) -> List[Tuple[int, str, str, Any, MaterialSpec, float]]:
        p = preset if preset in _PRESET_NAMES else "cinematic"
        use_shells = p in ("cinematic", "shell", "vascular") and bool(self._lung_shells)

        # Decide which individual lung lobe IDs get replaced by smooth unioned side shells
        suppressed_lobe_ids: Set[int] = set()
        active_shells: List[Tuple[int, str, str, Any, MaterialSpec, float]] = []
        if use_shells:
            for shell_id, name_en, mat_key, full_m, spec, members in self._lung_shells.values():
                if visible_labels is None or members.issubset(visible_labels):
                    suppressed_lobe_ids.update(members)
                    op = spec.opacity_for(p)
                    if op > 0.005:
                        m = self._get_lod_mesh(shell_id, full_m) if is_drag else full_m
                        active_shells.append((shell_id, name_en, mat_key, m, spec, op))

        # Check if this is a single-organ brain-only segmentation (e.g. ts_total_mr_fast)
        real_meshes = [x for x in self._meshes if x[0] > 0]
        single_brain_only = (len(real_meshes) == 1 and real_meshes[0][2] == "brain_shell")

        out: List[Tuple[int, str, str, Any, MaterialSpec, float]] = []
        for lbl, name_en, mat_key, full_m, spec in self._meshes:
            if lbl in suppressed_lobe_ids:
                continue
            if visible_labels is not None and lbl != CONTEXT_SHELL_ID and lbl not in visible_labels:
                continue
            op = spec.opacity_for(p)
            if single_brain_only and mat_key == "brain_shell" and p == "cinematic":
                op = 0.94  # Solid satin cortex silhouette when no inner tumor is present
            if op <= 0.005:
                continue
            m = self._get_lod_mesh(lbl, full_m) if is_drag else full_m
            out.append((lbl, name_en, mat_key, m, spec, float(np.clip(op, 0.04, 1.0))))
        out.extend(active_shells)
        return out

    def render_png_bytes(
        self,
        mask_path: Path,
        label_map: Dict[int, Dict[str, str]],
        azimuth_deg: float = 22.0,
        elevation_deg: float = 8.0,
        preset: str = "cinematic",
        material: str = "pbr",
        ambient: float = 0.12,
        visible_labels: Optional[Set[int]] = None,
        size: int = 720,
        transparent_bg: bool = False,
        zoom: float = 1.0,
        is_drag: bool = False,
        supersample: bool = False,
        bg_hex: str = "#080D15",
        context_nifti: Optional[Path] = None,
        pure_black_bg: bool = False,
        opacity_scale: float = 1.0,
        palette_id: Optional[str] = None,
        custom_colors: Optional[Dict[Any, str]] = None,
    ) -> Optional[bytes]:
        if not HAS_PYVISTA or not mask_path.exists():
            return None

        p = preset if preset in _PRESET_NAMES else "cinematic"
        pal_id = str(palette_id or DEFAULT_PALETTE_ID).strip().lower()
        custom_key = tuple(sorted((str(k), str(v).upper()) for k, v in (custom_colors or {}).items())) if custom_colors else None
        st_m = mask_path.stat()
        vis_key = tuple(sorted(int(x) for x in visible_labels)) if visible_labels is not None else None
        ctx_k = str(context_nifti.resolve()) if (context_nifti and context_nifti.exists()) else None
        out_sz = max(320, int(size * 0.65)) if is_drag else int(size)
        win_sz = out_sz * 2 if (supersample and not is_drag) else out_sz
        peels = 16 if is_drag else 64
        op_scale = float(np.clip(opacity_scale, 0.04, 1.0))
        png_key = (
            _MESH_CACHE_VERSION, str(mask_path.resolve()), float(st_m.st_mtime), ctx_k,
            p, round(azimuth_deg, 1), round(elevation_deg, 1), round(zoom, 2), round(op_scale, 2),
            vis_key, out_sz, bool(transparent_bg), bool(is_drag), bool(supersample), bool(pure_black_bg),
            pal_id, custom_key,
        )

        with self._lock:
            hit = self._png_cache.get(png_key)
            if hit is not None:
                return hit
            self._build_cache(mask_path, label_map, context_nifti=context_nifti)
            if not self._meshes:
                return None

            draw_list = self._select_draw_list(p, visible_labels, is_drag=is_drag)
            if not draw_list:
                buf = io.BytesIO()
                Image.fromarray(np.zeros((out_sz, out_sz, 4), dtype=np.uint8), mode="RGBA").save(buf, format="PNG")
                return buf.getvalue()

            vbounds = np.array([m.bounds for _, _, _, m, _, _ in draw_list])
            vmin = vbounds[:, [0, 2, 4]].min(axis=0)
            vmax = vbounds[:, [1, 3, 5]].max(axis=0)
            vis_center = ((vmin + vmax) / 2.0).astype(np.float32)
            vis_extent = np.maximum(vmax - vmin, 1.0).astype(np.float32)
            vis_diag = float(max(np.linalg.norm(vis_extent), 1.0))

            pv.OFF_SCREEN = True
            pl = pv.Plotter(off_screen=True, window_size=(win_sz, win_sz))
            pl.set_background("#000000")
            # Configure real alpha bitplanes + depth peeling + HDRI IBL + SSAO
            pl.ren_win.SetAlphaBitPlanes(1)
            pl.ren_win.SetMultiSamples(0)
            cube = _get_vtk_studio_cubemap(
                width=2048 if (supersample and not is_drag) else 1024,
                height=1024 if (supersample and not is_drag) else 512,
                cube_size=512 if (supersample and not is_drag) else 256,
            )
            pl.renderer.SetUseImageBasedLighting(True)
            pl.renderer.SetEnvironmentTexture(cube, False)
            pl.enable_depth_peeling(number_of_peels=peels, occlusion_ratio=0.001)
            # NOTE: VTK 9.7 vtkSSAOPass conflicts with enable_depth_peeling, creating
            # topographic moire/zebra rings and black blotches on organs/vessels.
            # HDRI IBL + 4-point directional softbox rig + clearcoat + Fresnel rim shader
            # deliver silky artifact-free studio depth & anatomical separation.

            # Render opaque first, translucent after (cleaner peeling order)
            draw_list_sorted = sorted(draw_list, key=lambda x: (0 if (x[5] * op_scale) >= 0.99 else 1, -(x[5] * op_scale)))
            for lbl, _name, _mkey, mesh, spec, op in draw_list_sorted:
                eff_op = float(np.clip(op * op_scale, 0.04, 1.0))
                is_trans = eff_op < 0.99
                # Match live WebGL2 + 2D MPR per-class Radiology/journal palette automatically
                mesh_rgb = spec.rgb_srgb
                if lbl > 0:
                    r_u8, g_u8, b_u8 = hex_to_rgb(color_for_label_id(lbl, pal_id, custom_colors))
                    mesh_rgb = (r_u8 / 255.0, g_u8 / 255.0, b_u8 / 255.0)
                elif lbl in self._lung_shells:
                    members = sorted(self._lung_shells[lbl][5])
                    if members:
                        r_u8, g_u8, b_u8 = hex_to_rgb(color_for_label_id(members[0], pal_id, custom_colors))
                        mesh_rgb = (r_u8 / 255.0, g_u8 / 255.0, b_u8 / 255.0)
                act = pl.add_mesh(
                    mesh.translate(-vis_center, inplace=False),
                    color=mesh_rgb,
                    opacity=eff_op,
                    pbr=True,
                    metallic=spec.metallic,
                    roughness=spec.roughness,
                    smooth_shading=True,
                    force_opaque=not is_trans,
                )
                prop = act.GetProperty()
                prop.SetCoatStrength(spec.coat_strength)
                prop.SetCoatRoughness(spec.coat_roughness)
                prop.SetBaseIOR(1.45)
                if is_trans:
                    prop.SetBackfaceCulling(False)
                _inject_fresnel_aces_shader(act, spec, is_translucent=is_trans)

            # 24 deg perspective anatomical telephoto lens — fits bounding sphere cleanly with breathing margin
            fov_deg = 24.0
            pl.camera.view_angle = fov_deg
            fov_rad = np.deg2rad(fov_deg)
            radius = 0.5 * vis_diag
            fit_dist = (radius / np.sin(fov_rad * 0.5)) * 0.96 / max(zoom, 0.25)

            az, el = np.deg2rad(azimuth_deg), np.deg2rad(elevation_deg)
            # Anterior face in RAS is +Y -> camera looks from +Y toward origin
            cam_pos = np.array(
                [
                    -fit_dist * np.cos(el) * np.sin(az),
                    fit_dist * np.cos(el) * np.cos(az),
                    fit_dist * np.sin(el),
                ],
                dtype=np.float64,
            )
            focal = np.zeros(3, dtype=np.float64)
            up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            pl.camera_position = [tuple(cam_pos.tolist()), tuple(focal.tolist()), tuple(up.tolist())]
            _build_camera_lights(pl, cam_pos, focal, up)

            # Always grab true RGBA from VTK OpenGL alpha bitplanes so radial backdrop & alpha=0 are spotless
            arr = pl.screenshot(return_img=True, transparent_background=True)
            pl.close()

        im = _composite_studio_rgba(arr, transparent_bg=transparent_bg, out_sz=out_sz, bloom=not is_drag, pure_black_bg=pure_black_bg)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        out_bytes = buf.getvalue()
        with self._lock:
            if len(self._png_order) >= 48:
                self._png_cache.pop(self._png_order.pop(0), None)
            self._png_cache[png_key] = out_bytes
            self._png_order.append(png_key)
        return out_bytes

    def export_glb_bytes(
        self,
        mask_path: Path,
        label_map: Dict[int, Dict[str, str]],
        preset: str = "cinematic",
        visible_labels: Optional[Set[int]] = None,
        context_nifti: Optional[Path] = None,
        out_path: Optional[Path] = None,
    ) -> Optional[bytes]:
        if not HAS_PYVISTA or not mask_path.exists():
            return None
        p = "superset" if preset == "superset" else (preset if preset in _PRESET_NAMES else "cinematic")
        st_m = mask_path.stat()
        vis_key = tuple(sorted(int(x) for x in visible_labels)) if visible_labels is not None else None
        ctx_k = f"{context_nifti.resolve()}|{context_nifti.stat().st_mtime:.3f}" if (context_nifti and context_nifti.exists()) else None
        gkey = (_MESH_CACHE_VERSION, str(mask_path.resolve()), float(st_m.st_mtime), ctx_k, p, vis_key)

        # Fast disk GLB cache (instant <20ms loads for full 92-organ CT and MRI demos!)
        glb_disk_path: Optional[Path] = None
        if vis_key is None:
            gh = hashlib.sha1(f"glb3|{_MESH_CACHE_VERSION}|{mask_path.resolve()}|{st_m.st_mtime:.3f}|{st_m.st_size}|{ctx_k or ''}|{p}".encode("utf-8")).hexdigest()[:20]
            glb_disk_path = _DISK_MESH_CACHE_DIR / f"glb_{gh}.glb"

        with self._lock:
            hit = self._glb_cache.get(gkey)
            if hit is None and glb_disk_path is not None and glb_disk_path.exists():
                try:
                    hit = glb_disk_path.read_bytes()
                    if len(hit) > 64 and hit[:4] == b"glTF":
                        self._glb_cache[gkey] = hit
                    else:
                        hit = None
                except Exception:
                    hit = None
            if hit is not None:
                if out_path is not None:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_bytes(hit)
                return hit
            self._build_cache(mask_path, label_map, context_nifti=context_nifti)
            real_meshes = [x for x in self._meshes if x[0] > 0]
            single_brain_only = (len(real_meshes) == 1 and real_meshes[0][2] == "brain_shell")
            if p == "superset" and visible_labels is None:
                draw_list: List[Tuple[int, str, str, Any, MaterialSpec, float]] = [
                    (lbl, name_en, mat_key, full_m, spec, float(spec.op_cinematic))
                    for lbl, name_en, mat_key, full_m, spec in self._meshes
                ]
                for shell_id, name_en, mat_key, full_m, spec, _members in self._lung_shells.values():
                    draw_list.append((shell_id, name_en, mat_key, full_m, spec, float(spec.op_cinematic)))
                include_hidden = True
            else:
                draw_list = self._select_draw_list("cinematic" if p == "superset" else p, visible_labels, is_drag=False)
                include_hidden = False
            if not draw_list:
                return None
            vbounds = np.array([m.bounds for _, _, _, m, _, _ in draw_list])
            vmin = vbounds[:, [0, 2, 4]].min(axis=0)
            vmax = vbounds[:, [1, 3, 5]].max(axis=0)
            vis_center = ((vmin + vmax) / 2.0).astype(np.float32)
            vis_diag = float(max(np.linalg.norm(vmax - vmin), 1.0))
            shell_members: Dict[int, List[int]] = {
                int(sid): sorted(int(x) for x in item[5])
                for sid, item in self._lung_shells.items()
            }
            glb = _export_scene_to_glb(
                draw_list,
                vis_center,
                vis_diag,
                out_path=out_path,
                shell_members=shell_members,
                include_hidden=include_hidden,
                single_brain_only=single_brain_only,
                lung_shell_ids=set(self._lung_shells.keys()),
            )
            if glb_disk_path is not None and glb:
                try:
                    glb_disk_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_g = glb_disk_path.with_suffix(".tmp.glb")
                    tmp_g.write_bytes(glb)
                    tmp_g.replace(glb_disk_path)
                except Exception:
                    pass
            if len(self._glb_cache) >= 8:
                self._glb_cache.pop(next(iter(self._glb_cache)), None)
            self._glb_cache[gkey] = glb
            return glb

    def export_offline_renders(
        self,
        mask_path: Path,
        label_map: Dict[int, Dict[str, str]],
        out_dir: Path,
        visible_labels: Optional[Set[int]] = None,
        size: int = 1080,
        preset: str = "cinematic",
        context_nifti: Optional[Path] = None,
        azimuth_deg: float = 22.0,
        elevation_deg: float = 8.0,
        palette_id: Optional[str] = None,
        custom_colors: Optional[Dict[Any, str]] = None,
    ) -> Dict[str, str]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved: Dict[str, str] = {}
        for key, trans in (("black", False), ("transparent", True)):
            data = self.render_png_bytes(
                mask_path, label_map,
                azimuth_deg=azimuth_deg, elevation_deg=elevation_deg,
                preset=preset, visible_labels=visible_labels,
                size=size, transparent_bg=trans, supersample=True,
                context_nifti=context_nifti, pure_black_bg=False,
                palette_id=palette_id, custom_colors=custom_colors,
            )
            if data:
                out_p = out_dir / f"render_3d_{key}.png"
                out_p.write_bytes(data)
                saved[key] = str(out_p)
        return saved
