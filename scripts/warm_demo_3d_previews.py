"""
Render Radiology-grade 3D previews for all CT/MRI public examples and pre-warm
the interactive WebGL2 `.glb` disk cache (`cache/3d_meshes/`) for every demo manifest
so clicking any example in the multi-example gallery renders 60 FPS 3D instantaneously.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUB = ROOT / "assets" / "public_samples"
FE_PUB = ROOT / "frontend" / "assets" / "public_samples"
SAMPLES = ROOT / "sample_cases"

sys.path.insert(0, str(ROOT / "backend"))
from vtk_renderer import OfflineVTKRenderer


RENDER_3D_PREVIEWS = {
    "demo_ct_kits23_renal_manifest.json": "public_ct_kits23_3d.png",
    "demo_ct_liver_segments_manifest.json": "public_ct_liver_segments_3d.png",
    "demo_ct_synapse_abdomen_manifest.json": "public_ct_synapse_3d.png",
    "demo_mri_amos_abdomen_manifest.json": "public_mri_abdomen_3d.png",
    "demo_mri_acdc_cardiac_manifest.json": "public_mri_acdc_cardiac_3d.png",
}


def main() -> int:
    renderer = OfflineVTKRenderer()
    assert renderer.is_available(), "PyVista/VTK renderer unavailable"

    manifests = sorted(SAMPLES.glob("demo*_manifest.json"))
    print(f"Found {len(manifests)} demo manifests in {SAMPLES}", flush=True)

    for mp in manifests:
        data = json.loads(mp.read_text(encoding="utf-8"))
        mask_p = Path(data.get("deidentified_mask_path") or data.get("overlay_mask_path") or "")
        vol_p = Path(data.get("working_input") or "")
        lm = {int(k): v for k, v in (data.get("label_map") or {}).items()}
        mod = str(data.get("modality") or "CT").upper()
        if not mask_p.is_file():
            print(f"SKIP {mp.name}: missing mask {mask_p}", flush=True)
            continue

        ctx_p = None
        if "brats" in mp.name.lower() or "mri_manifest" in mp.name.lower():
            if vol_p.is_file():
                ctx_p = vol_p

        # 1. Pre-warm interactive Three.js GLB cache
        glb = renderer.export_glb_bytes(
            mask_p,
            lm,
            preset="cinematic",
            context_nifti=ctx_p,
        )
        print(f"GLB_WARM {mp.name:40s} mod={mod:3s} glb={(len(glb)/1024) if glb else 0:.1f} KB", flush=True)

        # 2. Render crisp 3D studio thumbnail for newly added CT & MRI demos
        out_name = RENDER_3D_PREVIEWS.get(mp.name)
        if out_name and glb:
            png = renderer.render_png_bytes(
                mask_p,
                lm,
                preset="cinematic",
                azimuth_deg=22.0,
                elevation_deg=10.0,
                size=768,
                context_nifti=ctx_p,
            )
            if png:
                dst_pub = PUB / out_name
                dst_fe = FE_PUB / out_name
                dst_pub.write_bytes(png)
                shutil.copy2(dst_pub, dst_fe)
                data["preview_url"] = f"/assets/public_samples/{out_name}"
                mp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  -> 3D_THUMB {out_name} ({len(png)/1024:.1f} KB) updated in {mp.name}", flush=True)
            else:
                print(f"  -> WARN 3D_THUMB returned None for {mp.name}", flush=True)

    print("ALL 3D PREVIEWS & GLB CACHES WARMED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
