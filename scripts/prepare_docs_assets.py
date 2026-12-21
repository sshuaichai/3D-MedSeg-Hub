"""Prepare self-contained assets for the GitHub Pages documentation site (`docs/`):
1. Exports 3 lightweight real clinical 3D GLB models from bundled public CT samples
   using OfflineVTKRenderer so visitors can interactively rotate/recolor real organs in WebGL2.
2. Copies curated Blender/PyVista 3D renders, multi-modality previews, and Three.js vendor modules.
3. Generates compact `docs/data/models.json` and `docs/data/release_meta.json` from repo truth.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from vtk_renderer import OfflineVTKRenderer  # noqa: E402


def main() -> int:
    docs = PROJECT_ROOT / "docs"
    img_dir = docs / "assets" / "img"
    mod_dir = docs / "assets" / "models"
    data_dir = docs / "data"
    three_dst = docs / "vendor" / "three"

    for d in (img_dir, mod_dir, data_dir, three_dst):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy Three.js vendor files (100% self-contained, zero CDN flakiness)
    three_src = PROJECT_ROOT / "frontend" / "vendor" / "three"
    for fn in ("three.module.min.js", "GLTFLoader.js", "OrbitControls.js", "BufferGeometryUtils.js"):
        sp = three_src / fn
        if sp.is_file():
            shutil.copy2(sp, three_dst / fn)

    # 2. Copy curated icon, hero, cinematic 3D renders, and multi-modality fusion previews
    img_sources = [
        (PROJECT_ROOT / "assets" / "icon.png", "icon.png"),
        (PROJECT_ROOT / "assets" / "hero_3d.png", "hero_3d.png"),
        (PROJECT_ROOT / "assets" / "renders" / "surgical_3d_showcase.png", "surgical_3d_showcase.png"),
        (PROJECT_ROOT / "assets" / "renders" / "surgical_solid.png", "surgical_solid.png"),
        (PROJECT_ROOT / "assets" / "renders" / "surgical_shell.png", "surgical_shell.png"),
        (PROJECT_ROOT / "assets" / "renders" / "surgical_vascular.png", "surgical_vascular.png"),
        (PROJECT_ROOT / "assets" / "renders" / "real_3d_render_front.png", "real_3d_render_front.png"),
        (PROJECT_ROOT / "assets" / "renders" / "real_3d_render_oblique.png", "real_3d_render_oblique.png"),
        (PROJECT_ROOT / "assets" / "public_samples" / "public_ct_kits23_3d.png", "public_ct_kits23_3d.png"),
        (PROJECT_ROOT / "assets" / "public_samples" / "public_ct_kits23_fusion.png", "public_ct_kits23_fusion.png"),
        (PROJECT_ROOT / "assets" / "public_samples" / "public_ct_liver_segments_3d.png", "public_ct_liver_segments_3d.png"),
        (PROJECT_ROOT / "assets" / "public_samples" / "public_ct_liver_vessels_3d.png", "public_ct_liver_vessels_3d.png"),
        (PROJECT_ROOT / "assets" / "public_samples" / "public_ct_synapse_3d.png", "public_ct_synapse_3d.png"),
        (PROJECT_ROOT / "assets" / "public_samples" / "public_mri_brats_3d.png", "public_mri_brats_3d.png"),
        (PROJECT_ROOT / "assets" / "public_samples" / "public_mri_abdomen_3d.png", "public_mri_abdomen_3d.png"),
        (PROJECT_ROOT / "assets" / "public_samples" / "public_acdc_cardiac_mri_fusion.png", "public_acdc_cardiac_mri_fusion.png"),
        (PROJECT_ROOT / "assets" / "public_samples" / "public_us_camus_cardiac_fusion.png", "public_us_camus_cardiac_fusion.png"),
        (PROJECT_ROOT / "assets" / "public_samples" / "public_us_busi_hf_onnx_fusion.png", "public_us_busi_hf_onnx_fusion.png"),
    ]
    copied = 0
    for src, name in img_sources:
        if src.is_file():
            shutil.copy2(src, img_dir / name)
            copied += 1
    print(f"COPIED_IMAGES={copied}")

    # 3. Export 3 real lightweight interactive GLB models from bundled public CT/MRI masks
    vtk = OfflineVTKRenderer()
    glb_specs = [
        (
            "kits23_renal.glb",
            PROJECT_ROOT / "assets" / "public_samples" / "ct_kits23_renal" / "ct_kits23_mask.nii.gz",
            {
                1: {"key": "kidney", "en": "Kidney Parenchyma", "zh": "肾实质"},
                2: {"key": "kidney_tumor", "en": "Renal Tumor", "zh": "肾肿瘤"},
                3: {"key": "kidney_cyst", "en": "Renal Cyst", "zh": "肾囊肿"},
            },
        ),
        (
            "liver_segments.glb",
            PROJECT_ROOT / "assets" / "public_samples" / "ct_liver_segments" / "ct_liver_segments_mask.nii.gz",
            {i: {"key": f"liver_segment_{i}", "en": f"Liver Segment {i}", "zh": f"肝段 S{i}"} for i in range(1, 9)},
        ),
        (
            "brats_glioma.glb",
            PROJECT_ROOT / "assets" / "public_samples" / "mri_brats_4seq" / "brats_mri_mask.nii.gz",
            {
                1: {"key": "necrotic_core", "en": "Necrotic Core", "zh": "坏死核心"},
                2: {"key": "edema", "en": "Peritumoral Edema", "zh": "瘤周水肿"},
                3: {"key": "enhancing_tumor", "en": "Enhancing Tumor", "zh": "增强肿瘤"},
            },
        ),
    ]
    for out_name, mask_p, lm in glb_specs:
        if mask_p.is_file() and vtk.is_available():
            glb_bytes = vtk.export_glb_bytes(mask_p, lm, preset="cinematic")
            if glb_bytes:
                dst = mod_dir / out_name
                dst.write_bytes(glb_bytes)
                print(f"EXPORTED_GLB {out_name}: {len(glb_bytes)/1024/1024:.2f} MB")

    # 4. Generate compact docs/data/models.json from registry/models.json
    reg = json.loads((PROJECT_ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    compact_models = []
    for m in reg.get("models", []):
        compact_models.append({
            "id": m.get("id", ""),
            "name": m.get("name", ""),
            "engine": m.get("engine", ""),
            "subproject": m.get("subproject", ""),
            "modality": m.get("modality", "CT"),
            "structures_count": m.get("structures_count", 0),
            "vram_gb": m.get("vram_gb", 6),
            "size_mb": m.get("size_mb", 0),
            "license": m.get("license", ""),
            "download_mode": m.get("download_mode", ""),
            "download_url": m.get("download_url") or "",
            "backup_download_url": m.get("backup_download_url") or "",
            "backup_size_mb": m.get("backup_size_mb") or 0,
            "upstream_url": m.get("upstream_url") or "",
            "training_data": m.get("training_data") or "",
            "metrics": m.get("metrics") or "",
            "cohort_tier": m.get("cohort_tier") or "",
            "clinical_tags": m.get("clinical_tags") or [],
            "hosted_release": "sshuaichai/3D-MedSeg-Hub/releases/download/weights-v1.0/" in str(m.get("download_url") or ""),
            "has_backup_mirror": bool(m.get("backup_download_url")),
        })
    (data_dir / "models.json").write_text(
        json.dumps({"updated_at": reg.get("updated_at", ""), "count": len(compact_models), "models": compact_models}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 5. Write docs/data/release_meta.json with exact current installer SHA-256 & size
    sha_p = PROJECT_ROOT / "installer_out" / "3D-MedSeg-Hub-Setup-v3.0.0-Win64.exe.sha256"
    exe_p = PROJECT_ROOT / "installer_out" / "3D-MedSeg-Hub-Setup-v3.0.0-Win64.exe"
    sha_val = sha_p.read_text(encoding="utf-8").strip().split()[0] if sha_p.is_file() else ""
    size_mb = round(exe_p.stat().st_size / (1024 * 1024), 1) if exe_p.is_file() else 465.0
    (data_dir / "release_meta.json").write_text(
        json.dumps({
            "version": "3.0.0",
            "installer_name": "3D-MedSeg-Hub-Setup-v3.0.0-Win64.exe",
            "installer_url": "https://github.com/sshuaichai/3D-MedSeg-Hub/releases/download/v3.0.0/3D-MedSeg-Hub-Setup-v3.0.0-Win64.exe",
            "installer_sha256": sha_val,
            "installer_size_mb": size_mb,
            "weights_release_url": "https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-v1.0",
            "backup_weights_release_url": "https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-backup-v1.0",
            "repo_url": "https://github.com/sshuaichai/3D-MedSeg-Hub",
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"DOCS_DATA_READY models={len(compact_models)} sha256={sha_val[:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
