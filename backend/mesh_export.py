"""
3D Surface Mesh (Binary STL / ASCII OBJ) & Individual Binary Mask Exporter.

Exports anatomical structures in exact NIfTI physical millimeter coordinates
(so meshes align directly with 3D Slicer / DICOM physical space) using pure
scikit-image + NumPy with optional Laplacian smoothing.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import nibabel as nib
import numpy as np
from skimage.measure import marching_cubes


def _safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", text).strip("_") or "structure"


def _laplacian_smooth(verts: np.ndarray, faces: np.ndarray, iterations: int = 5, lam: float = 0.45) -> np.ndarray:
    if iterations <= 0 or len(verts) == 0 or len(faces) == 0:
        return verts
    n = len(verts)
    out = verts.astype(np.float64).copy()
    # Build adjacency using sparse COO-like accumulation via np.add.at
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    src = np.concatenate([i0, i1, i1, i2, i2, i0])
    dst = np.concatenate([i1, i0, i2, i1, i0, i2])
    counts = np.zeros(n, dtype=np.float64)
    np.add.at(counts, src, 1.0)
    counts = np.maximum(counts, 1.0)[:, None]

    for _ in range(iterations):
        sums = np.zeros_like(out)
        np.add.at(sums, src, out[dst])
        avg = sums / counts
        out = out + lam * (avg - out)
    return out.astype(np.float32)


def _decimate_by_step(verts: np.ndarray, faces: np.ndarray, max_faces: int) -> Tuple[np.ndarray, np.ndarray]:
    if max_faces <= 0 or len(faces) <= max_faces:
        return verts, faces
    # Simple spatial voxel vertex clustering fallback for huge organs
    ratio = (len(faces) / float(max_faces)) ** 0.5
    mins = verts.min(axis=0)
    span = np.maximum(verts.max(axis=0) - mins, 1e-3)
    cell = float(np.mean(span)) / max(12.0, 96.0 / max(ratio, 1.0))
    keys = np.floor((verts - mins) / max(cell, 1e-3)).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    new_verts = np.zeros((len(uniq), 3), dtype=np.float32)
    counts = np.zeros((len(uniq), 1), dtype=np.float32)
    np.add.at(new_verts, inv, verts)
    np.add.at(counts, inv, 1.0)
    new_verts /= np.maximum(counts, 1.0)
    new_faces = inv[faces]
    valid = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 0] != new_faces[:, 2])
    )
    new_faces = new_faces[valid]
    return (new_verts, new_faces) if len(new_faces) > 0 else (verts, faces)


def write_binary_stl(path: Path, verts: np.ndarray, faces: np.ndarray, header_text: str = "3D MedSeg Hub") -> None:
    """Write a binary STL file (exact standard format, readable by 3D Slicer / Blender / slicers)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tris = verts[faces]  # (F, 3, 3)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-12))

    dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    data = np.empty(len(faces), dtype=dtype)
    data["normal"] = normals.astype(np.float32)
    data["v0"] = tris[:, 0].astype(np.float32)
    data["v1"] = tris[:, 1].astype(np.float32)
    data["v2"] = tris[:, 2].astype(np.float32)
    data["attr"] = 0

    hdr = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", len(faces)))
        data.tofile(f)


def write_ascii_obj(path: Path, verts: np.ndarray, faces: np.ndarray, group_name: str = "organ") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Exported by 3D MedSeg Hub\no {_safe_filename(group_name)}\n")
        for v in verts:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for tri in faces:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")


def export_mask_to_meshes(
    mask_path: Path,
    output_dir: Path,
    label_map: Optional[Dict[Any, Any]] = None,
    formats: Iterable[str] = ("stl", "obj"),
    selected_labels: Optional[Iterable[int]] = None,
    smooth_iterations: int = 4,
    max_faces_per_organ: int = 50000,
) -> Dict[str, Any]:
    """Export per-organ 3D meshes and a merged mesh in physical mm coordinates."""
    mask_nii = nib.as_closest_canonical(nib.load(str(mask_path)))
    mdata = np.rint(mask_nii.get_fdata()).astype(np.int32)
    if mdata.ndim == 4:
        mdata = mdata[..., 0]
    affine = mask_nii.affine

    mesh_dir = Path(output_dir).resolve() / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    fmts = [f.lower().lstrip(".") for f in formats]
    unique_labels = [int(v) for v in np.unique(mdata) if int(v) > 0]
    if selected_labels is not None:
        sel = {int(x) for x in selected_labels}
        unique_labels = [l for l in unique_labels if l in sel]

    exported: List[Dict[str, Any]] = []
    merged_verts: List[np.ndarray] = []
    merged_faces: List[np.ndarray] = []
    vert_offset = 0

    from scipy import ndimage as _ndi

    objs = _ndi.find_objects(mdata)
    for lbl in unique_labels:
        if lbl <= 0 or lbl > len(objs) or objs[lbl - 1] is None:
            continue
        sl = objs[lbl - 1]
        region_roi = mdata[sl] == lbl
        if int(np.count_nonzero(region_roi)) < 4:
            continue

        entry = (label_map or {}).get(lbl) or (label_map or {}).get(str(lbl))
        if isinstance(entry, dict):
            key = str(entry.get("key") or entry.get("en") or f"label_{lbl}")
            zh = str(entry.get("zh") or key)
        elif isinstance(entry, str):
            key, zh = entry, entry
        else:
            key, zh = f"label_{lbl}", f"结构_{lbl}"

        mins = np.array([int(sl[0].start), int(sl[1].start), int(sl[2].start)], dtype=np.float64)
        padded = np.pad(region_roi.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)
        try:
            verts_vox, faces, _, _ = marching_cubes(padded, level=0.5)
        except Exception:
            continue

        # Shift back from padded ROI to full volume voxel coordinates, then apply affine -> mm
        verts_vox = verts_vox - 1.0 + mins.astype(np.float64)[None, :]
        verts_mm = (verts_vox @ affine[:3, :3].T + affine[:3, 3][None, :]).astype(np.float32)

        if smooth_iterations > 0:
            verts_mm = _laplacian_smooth(verts_mm, faces, iterations=smooth_iterations)
        if max_faces_per_organ > 0 and len(faces) > max_faces_per_organ:
            verts_mm, faces = _decimate_by_step(verts_mm, faces, max_faces_per_organ)

        stem = f"{lbl:03d}_{_safe_filename(key)}"
        files: Dict[str, str] = {}
        if "stl" in fmts:
            stl_path = mesh_dir / f"{stem}.stl"
            write_binary_stl(stl_path, verts_mm, faces, header_text="MedSegHub Deidentified 3D Mesh")
            files["stl"] = str(stl_path)
        if "obj" in fmts:
            obj_path = mesh_dir / f"{stem}.obj"
            write_ascii_obj(obj_path, verts_mm, faces, group_name=stem)
            files["obj"] = str(obj_path)

        exported.append(
            {
                "label_id": lbl,
                "key": key,
                "zh": zh,
                "vertices": int(len(verts_mm)),
                "faces": int(len(faces)),
                "files": files,
            }
        )

        merged_verts.append(verts_mm)
        merged_faces.append(faces + vert_offset)
        vert_offset += len(verts_mm)

    merged_files: Dict[str, str] = {}
    if merged_verts:
        all_v = np.vstack(merged_verts)
        all_f = np.vstack(merged_faces)
        if "stl" in fmts:
            mp = mesh_dir / "all_structures_merged.stl"
            write_binary_stl(mp, all_v, all_f, header_text="MedSegHub Deidentified Merged")
            merged_files["stl"] = str(mp)
        if "obj" in fmts:
            mp = mesh_dir / "all_structures_merged.obj"
            write_ascii_obj(mp, all_v, all_f, group_name="all_structures_merged")
            merged_files["obj"] = str(mp)

    manifest = {
        "mesh_dir": str(mesh_dir),
        "formats": fmts,
        "count": len(exported),
        "merged_files": merged_files,
        "meshes": exported,
    }
    try:
        from privacy_export import export_blender_render_script

        bscript = export_blender_render_script(manifest, mesh_dir / "render_in_blender.py")
        manifest["blender_script"] = str(bscript)
    except Exception:
        pass
    (mesh_dir / "mesh_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def export_binary_masks(
    mask_path: Path,
    output_dir: Path,
    label_map: Optional[Dict[Any, Any]] = None,
    selected_labels: Optional[Iterable[int]] = None,
) -> List[str]:
    """Export one binary .nii.gz mask file per selected anatomical label."""
    mask_nii = nib.load(str(mask_path))
    mdata = np.rint(mask_nii.get_fdata()).astype(np.int32)
    if mdata.ndim == 4:
        mdata = mdata[..., 0]

    bin_dir = Path(output_dir).resolve() / "binary_masks"
    bin_dir.mkdir(parents=True, exist_ok=True)

    unique_labels = [int(v) for v in np.unique(mdata) if int(v) > 0]
    if selected_labels is not None:
        sel = {int(x) for x in selected_labels}
        unique_labels = [l for l in unique_labels if l in sel]

    saved: List[str] = []
    for lbl in unique_labels:
        entry = (label_map or {}).get(lbl) or (label_map or {}).get(str(lbl))
        key = (
            str(entry.get("key") or entry.get("en") or f"label_{lbl}")
            if isinstance(entry, dict)
            else str(entry or f"label_{lbl}")
        )
        out_p = bin_dir / f"{lbl:03d}_{_safe_filename(key)}.nii.gz"
        bin_arr = (mdata == lbl).astype(np.uint8)
        out_nii = nib.Nifti1Image(bin_arr, mask_nii.affine, mask_nii.header.copy())
        out_nii.set_data_dtype(np.uint8)
        nib.save(out_nii, str(out_p))
        saved.append(str(out_p))
    return saved
