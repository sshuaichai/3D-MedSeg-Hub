"""
Re-render ALL 3D showcase & E2E output assets using OfflineVTKRenderer v5.0
(SDF + PCHIP + FlyingEdges3D + WindowedSinc + Studio HDRI + PBR Clearcoat +
SSAO + Fresnel Rim + ACES Filmic + Selective Bloom).

Prints quantitative acceptance gates (clipped foreground %, cold vs cached timing,
volume drift %) so visual QA and Codex verification are evidence-backed.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

import nibabel as nib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import json
from label_registry import LabelRegistry
from vtk_renderer import OfflineVTKRenderer, _detect_nn_upsample_factor


def _clipped_fg_pct(png_bytes: bytes) -> float:
    import io
    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    arr = np.asarray(im)
    # Non-background: brighter than corner obsidian vignette threshold or alpha > 20
    fg = arr[..., 3] > 20 if (arr[..., 3].min() < 250) else (arr[..., :3].max(axis=-1) > 45)
    n_fg = int(np.count_nonzero(fg))
    if n_fg == 0:
        return 0.0
    clipped = np.all(arr[..., :3][fg] >= 254, axis=-1)
    return 100.0 * float(np.count_nonzero(clipped)) / float(n_fg)


def _mirror(src: Path, *dsts: Path) -> None:
    for d in dsts:
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, d)


def _pick_ids(lmap: Dict[int, Dict[str, str]], *keywords: str) -> Set[int]:
    out: Set[int] = set()
    kws = [k.lower() for k in keywords]
    for lid, info in lmap.items():
        if lid <= 0:
            continue
        name = (info.get("key") or info.get("en") or "").lower()
        if any(k in name for k in kws):
            out.add(int(lid))
    return out


def _build_hero_wide(ct_png: bytes, out_paths: List[Path]) -> None:
    """Compose a crisp 1600x900 widescreen hero banner with seamless obsidian-slate radial backdrop."""
    import io
    W, H = 1600, 900
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W * 0.68, H * 0.46
    r = np.sqrt(((xx - cx) / (W * 0.46)) ** 2 + ((yy - cy) / (H * 0.65)) ** 2)
    t = np.clip(1.0 - r, 0.0, 1.0) ** 1.55
    c_in = np.array([0x29, 0x37, 0x47], dtype=np.float32)
    c_out = np.array([0x08, 0x0D, 0x15], dtype=np.float32)
    bg = np.clip(c_out + (c_in - c_out) * t[..., None], 0, 255).astype(np.uint8)
    canvas = Image.fromarray(bg, mode="RGB").convert("RGBA")

    fg = Image.open(io.BytesIO(ct_png)).convert("RGBA")
    alpha = np.asarray(fg)[..., 3]
    nz = np.argwhere(alpha > 6)
    if len(nz):
        y0, x0 = nz.min(axis=0)
        y1, x1 = nz.max(axis=0) + 1
        fg = fg.crop((int(x0), int(y0), int(x1), int(y1)))
    target_h = int(H * 0.88)
    ratio = target_h / max(fg.height, 1)
    fg = fg.resize((int(fg.width * ratio), target_h), Image.Resampling.LANCZOS)
    px = int(W * 0.69 - fg.width // 2)
    py = int(H * 0.50 - fg.height // 2)
    canvas.alpha_composite(fg, (px, py))

    out = canvas.convert("RGB")
    for op in out_paths:
        op.parent.mkdir(parents=True, exist_ok=True)
        out.save(op, optimize=True)


def _check_volume_drift(renderer: OfflineVTKRenderer, mask_path: Path, target_labels: Dict[int, str]) -> None:
    nii = nib.as_closest_canonical(nib.load(str(mask_path)))
    data = np.rint(nii.get_fdata()).astype(np.int32)
    if data.ndim == 4:
        data = data[..., 0]
    vox_mm3 = float(np.prod(np.linalg.norm(nii.affine[:3, :3], axis=0)))
    by_id = {m[0]: m[3] for m in renderer._meshes}
    for lid, name in target_labels.items():
        mesh = by_id.get(lid)
        if mesh is None:
            continue
        raw_mm3 = float(np.count_nonzero(data == lid)) * vox_mm3
        if raw_mm3 <= 0:
            continue
        try:
            mesh_mm3 = abs(float(mesh.volume))
            drift = 100.0 * (mesh_mm3 - raw_mm3) / raw_mm3
            print(f"  VOL_DRIFT [{name} id={lid}]: raw={raw_mm3/1000:.2f}mL mesh={mesh_mm3/1000:.2f}mL drift={drift:+.2f}%")
        except Exception as exc:
            print(f"  VOL_DRIFT [{name} id={lid}]: unavailable ({exc})")


def main() -> int:
    r = OfflineVTKRenderer()
    assert r.is_available(), "PyVista/VTK unavailable"

    reg_data = json.loads((ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    models_by_id = {m["id"]: m for m in reg_data.get("models", [])}
    lreg = LabelRegistry(ROOT)
    ts_labels_raw = lreg.get_model_labels(models_by_id["ts_total"]).get("labels", [])
    ts_map = {int(x["id"]): {"key": x["key"], "en": x.get("en", x["key"]), "zh": x.get("zh", x["key"])} for x in ts_labels_raw}
    # Ensure RibFrac10 HD mask IDs match exact TotalSegmentator v2 IDs (fallback to case_eb963e205e label_index if any)
    eb_idx = ROOT / "outputs" / "case_eb963e205e" / "separate_labels" / "ts_total_fast" / "label_index.json"
    if eb_idx.exists():
        raw_eb = json.loads(eb_idx.read_text(encoding="utf-8")).get("labels", {})
        for k, v in raw_eb.items():
            ki = int(k)
            if ki > 0 and ki not in ts_map:
                ts_map[ki] = {"key": str(v), "en": str(v), "zh": str(v)}
    brats_map = {
        1: {"key": "necrotic_tumor_core", "en": "necrotic tumor core", "zh": "坏死核心"},
        2: {"key": "peritumoral_edema", "en": "peritumoral edema", "zh": "瘤周水肿"},
        3: {"key": "enhancing_tumor", "en": "enhancing tumor", "zh": "强化病灶"},
    }

    root_prev = ROOT / "assets" / "model_previews"
    fe_prev = ROOT / "frontend" / "assets" / "model_previews"
    root_pub = ROOT / "assets" / "public_samples"
    fe_pub = ROOT / "frontend" / "assets" / "public_samples"

    # ------------------------------------------------------------------
    # 1. RibFrac10 HD CT (92 labels) -> Hero + Public CT + Category Previews
    # ------------------------------------------------------------------
    ct_mask = root_pub / "ct_ribfrac10" / "ct_ribfrac10_mask_hd.nii.gz"
    if ct_mask.exists():
        print(f"\n[1/4] Rendering RibFrac10 HD CT ({ct_mask.name})...")
        t0 = time.perf_counter()
        whole_studio = r.render_png_bytes(ct_mask, ts_map, azimuth_deg=22.0, elevation_deg=7.0, preset="cinematic", size=1080, supersample=True)
        t_cold = time.perf_counter() - t0
        assert whole_studio
        whole_trans = r.render_png_bytes(ct_mask, ts_map, azimuth_deg=24.0, elevation_deg=7.0, preset="cinematic", size=1080, transparent_bg=True, supersample=True)
        assert whole_trans
        print(f"  COLD_BUILD+RENDER={t_cold:.2f}s clipped_fg={_clipped_fg_pct(whole_trans):.3f}%")
        _check_volume_drift(r, ct_mask, {5: "liver", 51: "heart", 2: "kidney_right", 52: "aorta"})

        # Save whole_body, public_ct_3d_render, hero_3d
        p_whole = root_prev / "whole_body.png"
        p_whole.write_bytes(whole_studio)
        _mirror(p_whole, fe_prev / "whole_body.png", root_pub / "public_ct_3d_render.png", fe_pub / "public_ct_3d_render.png")
        _build_hero_wide(whole_trans, [ROOT / "assets" / "hero_3d.png", ROOT / "frontend" / "assets" / "hero_3d.png"])

        # Category subset previews (exact clinically coherent subsets!)
        cat_specs = [
            ("lung_thorax.png", _pick_ids(ts_map, "lung", "trachea", "heart", "aorta", "pulmonary"), 20.0, 6.0, "cinematic"),
            ("heart_vessels.png", _pick_ids(ts_map, "heart", "aorta", "vena_cava", "pulmonary", "brachiocephalic", "carotid", "subclavian", "iliac_"), 18.0, 5.0, "cinematic"),
            ("liver_biliary.png", _pick_ids(ts_map, "liver", "gallbladder", "spleen", "stomach", "pancreas", "duodenum", "portal"), 16.0, 6.0, "cinematic"),
            ("kidney_renal.png", _pick_ids(ts_map, "kidney", "adrenal", "aorta", "vena_cava"), 16.0, 5.0, "cinematic"),
            ("spine_ribs.png", _pick_ids(ts_map, "rib_", "vertebrae", "sternum", "clavicula", "scapula", "spinal_cord", "costal_cartilages"), 26.0, 7.0, "solid"),
            ("muscles.png", _pick_ids(ts_map, "vertebrae", "sacrum", "hip", "femur", "rib_", "autochthon", "iliopsoas", "gluteus"), 155.0, 8.0, "solid"),
        ]
        for fname, vis_ids, az, el, preset in cat_specs:
            t1 = time.perf_counter()
            png = r.render_png_bytes(ct_mask, ts_map, azimuth_deg=az, elevation_deg=el, preset=preset, visible_labels=vis_ids or None, size=840, supersample=True)
            dt = time.perf_counter() - t1
            assert png
            dst = root_prev / fname
            dst.write_bytes(png)
            _mirror(dst, fe_prev / fname)
            print(f"  {fname}: preset={preset} labels={len(vis_ids)} time={dt:.2f}s clipped_fg={_clipped_fg_pct(png):.3f}%")

        # Also export GLB for RibFrac10 showcase!
        glb = r.export_glb_bytes(ct_mask, ts_map, preset="cinematic", out_path=ROOT / "cache" / "3d_meshes" / "ribfrac10_cinematic.glb")
        if glb:
            print(f"  GLB exported: {len(glb)/1024/1024:.2f} MB")

    # ------------------------------------------------------------------
    # 2. BraTS 4-Seq MRI Tumor + 1mm T1ce Cortical Glass Context Shell
    # ------------------------------------------------------------------
    brats_mask = root_pub / "mri_brats_4seq" / "brats_mri_mask.nii.gz"
    brats_t1ce = root_pub / "mri_brats_4seq" / "brats_mri_t1ce.nii.gz"
    if brats_mask.exists() and brats_t1ce.exists():
        print(f"\n[2/4] Rendering BraTS MRI Tumor + 1mm T1ce Brain Glass Shell...")
        t0 = time.perf_counter()
        mri_png = r.render_png_bytes(brats_mask, brats_map, azimuth_deg=52.0, elevation_deg=14.0, preset="cinematic", size=900, supersample=True, context_nifti=brats_t1ce)
        dt = time.perf_counter() - t0
        assert mri_png
        dst1 = root_prev / "mri_brain_3d.png"
        dst1.write_bytes(mri_png)
        _mirror(dst1, fe_prev / "mri_brain_3d.png", root_pub / "public_mri_brats_3d.png", fe_pub / "public_mri_brats_3d.png")
        print(f"  mri_brain_3d.png: time={dt:.2f}s clipped_fg={_clipped_fg_pct(mri_png):.3f}%")

    # ------------------------------------------------------------------
    # 3. Real E2E Output: case_eb963e205e (Amos22 5.0mm Z thick-slice CT!)
    # ------------------------------------------------------------------
    eb_mask = ROOT / "outputs" / "case_eb963e205e" / "segmentation_deidentified_transparent.nii.gz"
    if eb_mask.exists():
        print(f"\n[3/4] Rendering case_eb963e205e (Amos22 5.0mm Z, 106 labels)...")
        t0 = time.perf_counter()
        saved = r.export_offline_renders(eb_mask, ts_map, eb_mask.parent / "renders_3d", size=1080, preset="cinematic", azimuth_deg=22.0, elevation_deg=7.0)
        dt = time.perf_counter() - t0
        trans_b = Path(saved["transparent"]).read_bytes()
        print(f"  case_eb963e205e: time={dt:.2f}s clipped_fg={_clipped_fg_pct(trans_b):.3f}% files={list(saved.keys())}")
        _check_volume_drift(r, eb_mask, {5: "liver", 51: "heart", 2: "kidney_right", 52: "aorta"})

    # ------------------------------------------------------------------
    # 4. Real E2E Output: case_7122f05256 (BraTS ts_total_mr_fast ~3mm NN-upsampled!)
    # ------------------------------------------------------------------
    mr_mask = ROOT / "outputs" / "case_7122f05256" / "segmentation_deidentified_transparent.nii.gz"
    if mr_mask.exists():
        # Verify our NN-upsampling detector actually triggers on this exact mask!
        mn = nib.as_closest_canonical(nib.load(str(mr_mask)))
        md = np.rint(mn.get_fdata()).astype(np.int32) > 0
        sp = np.maximum(np.linalg.norm(mn.affine[:3, :3], axis=0), 1e-3)
        _, eff_sp, factors = _detect_nn_upsample_factor(md, sp)
        print(f"\n[4/4] Rendering case_7122f05256 (MR fast brain) NN_factors={factors} eff_sp={np.round(eff_sp, 2).tolist()}...")
        t0 = time.perf_counter()
        mr_lmap = {1: {"key": "brain", "en": "brain", "zh": "脑"}}
        saved = r.export_offline_renders(mr_mask, mr_lmap, mr_mask.parent / "renders_3d", size=1080, preset="cinematic", azimuth_deg=48.0, elevation_deg=12.0)
        dt = time.perf_counter() - t0
        trans_b = Path(saved["transparent"]).read_bytes()
        print(f"  case_7122f05256: time={dt:.2f}s clipped_fg={_clipped_fg_pct(trans_b):.3f}% files={list(saved.keys())}")
        _check_volume_drift(r, mr_mask, {1: "brain"})

    print("\nALL CINEMATIC V5.0 RENDERS COMPLETE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
