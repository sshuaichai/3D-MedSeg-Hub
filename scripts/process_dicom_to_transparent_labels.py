"""
Process a DICOM directory STRICTLY READ-ONLY into ZERO-METADATA, DE-IDENTIFIED,
TRANSPARENT segmentation labels under assets/dicom_labels/.

Pass the source directory via environment variable `MEDSEG_DICOM_SOURCE` or CLI arg.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pyvista as pv
import SimpleITK as sitk
from PIL import Image
from scipy import ndimage
from skimage.measure import marching_cubes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from image_io import load_or_convert_to_nifti
from privacy_export import (
    compute_dir_sha256_manifest,
    export_transparent_overlay_pngs,
    save_deidentified_nifti_mask,
    verify_no_phi_leak,
)
from render_real_anatomy_assets import classify_material, setup_studio_plotter
from runtime_manager import resolve_engine_python
from worker_runner import SubprocessEngineRunner


SOURCE_ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("MEDSEG_DICOM_SOURCE", ""))
OUT_ROOT = PROJECT_ROOT / "assets" / "dicom_labels"


def collect_phi_tokens_in_memory(dicom_dir: Path) -> list[str]:
    """Read potential PHI tag strings in memory ONLY for leak checking; NEVER print or save them."""
    tokens = set()
    # Include parent folder name tokens as potential identifiers
    for part in (dicom_dir.name, dicom_dir.parent.name):
        if part and part.lower() not in ("dic", "dicom"):
            tokens.add(part)
    dcm_files = sorted(dicom_dir.glob("*.dcm"))
    if dcm_files:
        r = sitk.ImageFileReader()
        r.SetFileName(str(dcm_files[0]))
        r.LoadPrivateTagsOff()
        r.ReadImageInformation()
        for tag in ("0010|0010", "0010|0020", "0010|0030", "0008|0080", "0008|0090"):
            if r.HasMetaDataKey(tag):
                val = r.GetMetaData(tag).strip()
                if len(val) >= 3:
                    tokens.add(val)
    return sorted(tokens)


def render_3d_from_mask_array(mask_path: Path, label_map: dict, out_transparent: Path, out_black: Path) -> int:
    nii = nib.as_closest_canonical(nib.load(str(mask_path)))
    mdata = np.rint(nii.get_fdata()).astype(np.int32)
    affine = nii.affine
    objs = ndimage.find_objects(mdata)

    items = []
    for idx, sl in enumerate(objs):
        if sl is None:
            continue
        lbl = idx + 1
        roi = mdata[sl] == lbl
        if int(np.count_nonzero(roi)) < 40:
            continue
        info = label_map.get(lbl) or label_map.get(str(lbl)) or {}
        name_en = info.get("key") or info.get("en") or f"label_{lbl}"
        mat = classify_material(name_en)
        if mat[4] < 0:  # Skip low-priority outer muscles for clean clinical view
            continue
        padded = np.pad(roi.astype(np.uint8), 1, mode="constant", constant_values=0)
        try:
            verts_vox, faces, _, _ = marching_cubes(padded, level=0.5)
        except Exception:
            continue
        mins = np.array([sl[0].start, sl[1].start, sl[2].start], dtype=np.float64)
        verts_vox = verts_vox - 1.0 + mins[None, :]
        verts_mm = (verts_vox @ affine[:3, :3].T + affine[:3, 3][None, :]).astype(np.float32)
        pv_faces = np.hstack([np.full((len(faces), 1), 3, dtype=np.int32), faces.astype(np.int32)]).ravel()
        mesh = pv.PolyData(verts_mm, pv_faces)
        if mesh.n_points < 20:
            continue
        mesh = mesh.smooth_taubin(n_iter=16, pass_band=0.09, normalize_coordinates=True)
        mesh = mesh.compute_normals(auto_orient_normals=True, consistent_normals=True)
        items.append((name_en, mesh, mat))

    if not items:
        return 0

    all_bounds = np.array([m.bounds for _, m, _ in items])
    mins_b = all_bounds[:, [0, 2, 4]].min(axis=0)
    maxs_b = all_bounds[:, [1, 3, 5]].max(axis=0)
    center = (mins_b + maxs_b) / 2.0
    diag = float(np.linalg.norm(maxs_b - mins_b))

    az, el = np.deg2rad(22.0), np.deg2rad(7.0)
    dist = diag * 1.48 / 1.22
    cam_pos = (-dist * np.cos(el) * np.sin(az), dist * np.cos(el) * np.cos(az), dist * np.sin(el))

    for out_p, trans in ((out_transparent, True), (out_black, False)):
        pl = setup_studio_plotter(960, 960, bg_top="#000000", bg_bottom="#000000")
        for nm, msh, (rgb, op, _sp, ro, _pr) in items:
            if "rib_" in nm.lower() or "costal_cartilages" in nm.lower():
                op = 0.48
            pl.add_mesh(msh.translate(-center, inplace=False), color=rgb, opacity=float(np.clip(op, 0.1, 1.0)), pbr=True, metallic=0.05, roughness=ro, smooth_shading=True)
        pl.camera_position = [cam_pos, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
        pl.camera.view_angle = 26.0
        arr = pl.screenshot(return_img=True, transparent_background=trans)
        pl.close()
        if trans:
            rgb = arr[..., :3]
            alpha = arr[..., 3] if arr.shape[-1] == 4 else np.full(rgb.shape[:2], 255, dtype=np.uint8)
            bg_mask = rgb.max(axis=-1) <= 2
            alpha = alpha.copy()
            alpha[bg_mask] = 0
            rgba = np.dstack([rgb, alpha])
            Image.fromarray(rgba, mode="RGBA").save(out_p)
        else:
            Image.fromarray(arr[..., :3], mode="RGB").save(out_p)
    return len(items)


def main() -> int:
    if not SOURCE_ROOT.exists():
        print("D:\\zhuomian\\Dicom not found", file=sys.stderr)
        return 1

    dcm_dirs = sorted(p for p in SOURCE_ROOT.rglob("*") if p.is_dir() and any(p.glob("*.dcm")))
    if not dcm_dirs:
        print("No DICOM series directories found", file=sys.stderr)
        return 1

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((PROJECT_ROOT / "config" / "app_config.json").read_text(encoding="utf-8"))
    ts_py = resolve_engine_python("totalsegmentator", app_config=cfg, cache_path=PROJECT_ROOT / "cache" / "runtime_probe.json")
    runner = SubprocessEngineRunner(PROJECT_ROOT)
    lm_raw = json.loads((PROJECT_ROOT / "subprojects" / "totalsegmentator" / "label_map.json").read_text(encoding="utf-8"))["tasks"]["total"]
    label_map = {int(k): v for k, v in lm_raw.items()}

    # Process ONLY into anonymized case_01, case_02 folders with zero raw image retention
    for idx, dcm_dir in enumerate(dcm_dirs, 1):
        case_tag = f"case_{idx:02d}"
        case_out = OUT_ROOT / case_tag
        if case_out.exists():
            shutil.rmtree(case_out)
        case_out.mkdir(parents=True, exist_ok=True)

        print(f"[{case_tag}] Snapshotting read-only SHA-256...", flush=True)
        h_before = compute_dir_sha256_manifest(dcm_dir, exts=(".dcm",))
        phi_tokens = collect_phi_tokens_in_memory(dcm_dir)

        tmp_work = Path(tempfile.mkdtemp(prefix=f"medseg_anon_{case_tag}_"))
        try:
            t0 = time.time()
            working_nifti = tmp_work / "input.nii.gz"
            _, io_meta = load_or_convert_to_nifti(dcm_dir, working_nifti)
            print(f"[{case_tag}] Running TotalSegmentator v2 GPU (fast 3mm, {io_meta['size']}, modality={io_meta['modality']})...", flush=True)
            res = runner.run_job(
                python_executable=ts_py["executable"],
                payload={
                    "action": "infer",
                    "engine": "totalsegmentator",
                    "weights_dir": str((PROJECT_ROOT / "weights" / "totalsegmentator").resolve()),
                    "input_path": str(working_nifti),
                    "output_dir": str(tmp_work / "seg_out"),
                    "task": "total",
                    "params": {"fast": True, "device": "gpu"},
                },
                progress_cb=lambda p, m: None,
            )
            raw_mask = Path(res["primary_mask_path"])
            elapsed = round(time.time() - t0, 2)

            deid_mask = case_out / "label_deidentified_transparent.nii.gz"
            deid_info = save_deidentified_nifti_mask(raw_mask, deid_mask)
            trans_info = export_transparent_overlay_pngs(deid_mask, case_out)
            n_meshes = render_3d_from_mask_array(
                deid_mask,
                label_map,
                case_out / "render_3d_transparent.png",
                case_out / "render_3d_black.png",
            )

            # Verify transparent backgrounds & zero metadata/PHI
            for pname, st in trans_info["stats"].items():
                assert st["bg_alpha_max"] == 0, f"{case_tag}/{pname}: bg_alpha_max != 0"
            t3d = np.array(Image.open(case_out / "render_3d_transparent.png").convert("RGBA"))
            assert int(t3d[0, 0, 3]) == 0, f"{case_tag}: 3D transparent corner alpha != 0"

            check_files = [
                deid_mask,
                case_out / "render_3d_transparent.png",
                case_out / "render_3d_black.png",
                *[Path(p) for p in trans_info["files"].values()],
            ]
            if phi_tokens:
                phi_res = verify_no_phi_leak(check_files, phi_tokens)
                assert phi_res["clean"], f"{case_tag}: PHI leak detected!"

            # Save strictly anonymous summary (NO source paths, NO names, NO dates, NO UIDs)
            mdata = np.rint(nib.load(str(deid_mask)).get_fdata()).astype(np.int32)
            uniq = [int(v) for v in np.unique(mdata) if int(v) > 0]
            summary = {
                "case_id": case_tag,
                "modality": io_meta["modality"],
                "num_structures": len(uniq),
                "rendered_3d_meshes": n_meshes,
                "elapsed_sec": elapsed,
                "raw_image_retained": False,
                "metadata_stripped": True,
                "deid_check": deid_info,
                "bg_alpha_max": {k: v["bg_alpha_max"] for k, v in trans_info["stats"].items()},
                "phi_hits": 0,
            }
            (case_out / "label_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[{case_tag}] DONE in {elapsed}s | structures={len(uniq)} | 3d_meshes={n_meshes} | raw_retained=False | PHI_hits=0", flush=True)
        finally:
            # Always wipe temporary working CT immediately!
            shutil.rmtree(tmp_work, ignore_errors=True)

        h_after = compute_dir_sha256_manifest(dcm_dir, exts=(".dcm",))
        assert h_before == h_after, f"{case_tag}: Source DICOM modified!"
        print(f"[{case_tag}] Source DICOM SHA-256 verified 100% UNCHANGED ({len(h_after)} slices).", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
