from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from gallery_manager import GalleryManager
from local_server import LocalWorkstationServer


def _http_post(base: str, ep: str, body: dict, timeout: int = 30) -> dict:
    req = urllib.request.Request(
        base + ep,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _http_get_bytes(base: str, ep: str, timeout: int = 30) -> bytes:
    with urllib.request.urlopen(base + ep, timeout=timeout) as r:
        return r.read()


def test_gallery_manager_auto_pairs_mixed_images_and_labels(tmp_path):
    aff = np.eye(4)
    img_dir = tmp_path / "imagesTr"
    lbl_dir = tmp_path / "labelsTr"
    img_dir.mkdir()
    lbl_dir.mkdir()

    paths = []
    for idx in range(1, 5):
        vol = np.random.RandomState(idx).normal(-500.0, 200.0, size=(24, 24, 20)).astype(np.float32)
        msk = np.zeros((24, 24, 20), dtype=np.uint8)
        msk[8:14, 8:14, 6:12] = 1
        ip = img_dir / f"nodule_{idx:02d}_0000.nii.gz"
        lp = lbl_dir / (f"nodule_{idx:02d}.nii.gz" if idx % 2 else f"nodule_{idx:02d}_label.nii.gz")
        nib.save(nib.Nifti1Image(vol, aff), str(ip))
        nib.save(nib.Nifti1Image(msk, aff), str(lp))
        paths.extend([str(ip), str(lp)])

    gm = GalleryManager(PROJECT_ROOT)
    res = gm.ingest_paths(paths=paths, max_slots=8, append=False)
    assert res["ok"] is True
    assert res["added_count"] == 4
    assert len(res["slots"]) == 4
    for s in res["slots"]:
        assert s["has_image"] is True
        assert s["fg_voxels"] == 6 * 6 * 6
        assert s["focus_voxel"] == [10, 10, 8]
        png = gm.render_slice_png(s["slot_id"], plane="axial", idx=8, wl=-600, ww=1500, alpha=0.55)
        assert png is not None and png.startswith(b"\x89PNG")
        glb = gm.get_mesh_glb(s["slot_id"], preset="cinematic")
        assert glb is not None and glb[:4] == b"glTF"


def test_gallery_http_endpoints_and_real_lung_nodule_showcase():
    srv = LocalWorkstationServer(PROJECT_ROOT, mode_override="local")
    base = srv.start().rstrip("/")
    try:
        res = _http_post(base, "/api/gallery/load-showcase", {"limit": 8}, timeout=60)
        assert res["ok"] is True
        assert len(res["slots"]) == 8
        first = res["slots"][0]
        glb = _http_get_bytes(base, f"/api/gallery/mesh?slot_id={first['slot_id']}&preset=cinematic", timeout=30)
        assert glb[:4] == b"glTF" and len(glb) > 1000
        png = _http_get_bytes(
            base,
            f"/api/gallery/slice?slot_id={first['slot_id']}&plane=axial&idx={first['focus_voxel'][2]}&wl=-600&ww=1500",
            timeout=30,
        )
        assert png.startswith(b"\x89PNG") and len(png) > 500

        rm1 = _http_post(base, "/api/gallery/remove", {"slot_id": first["slot_id"]})
        assert rm1["removed"] is True and len(rm1["slots"]) == 7

        rm_all = _http_post(base, "/api/gallery/remove", {"clear_all": True})
        assert rm_all["slots"] == []
    finally:
        srv.stop()


def test_gallery_frontend_wiring_complete():
    index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    gal_js = (PROJECT_ROOT / "frontend" / "js" / "gallery3d.js").read_text(encoding="utf-8")
    app_js = (PROJECT_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")
    assert 'data-view="gallery"' in index_html
    assert 'id="view-gallery"' in index_html
    for n in ("4", "6", "8"):
        assert f'data-gal-layout="{n}"' in index_html
    assert 'data-gal-mode="3d_only"' in index_html and 'data-gal-mode="quad"' in index_html
    assert 'id="btn-gal-autospin"' in index_html and 'id="btn-gal-cine"' in index_html
    assert 'id="btn-gal-showcase"' in index_html
    assert "Gallery3DController" in gal_js and "Gallery3DController" in app_js
    assert 'currentViewName === "gallery"' in app_js
    assert 'id="sel-palette"' in index_html and 'id="sel-gal-palette"' in index_html and 'id="gal-uniform-color"' in index_html


def test_publication_colorblind_safe_palettes_and_custom_color_api():
    from palettes import PUBLICATION_PALETTES, build_palette_lut, color_for_label_id, hex_to_rgb

    assert set(PUBLICATION_PALETTES.keys()) == {"radiology", "nature_npg", "okabe_ito", "tol_muted", "high_contrast"}
    for pid, meta in PUBLICATION_PALETTES.items():
        assert meta["colorblind_safe"] is True
        assert len(meta["colors"]) >= 8

    # Custom color override takes precedence over preset palette
    assert color_for_label_id(1, "nature_npg") == "#E64B35"
    assert color_for_label_id(1, "nature_npg", {"1": "#0072B2"}) == "#0072B2"
    lut = build_palette_lut("okabe_ito", {"2": "#CC79A7"})
    assert tuple(int(x) for x in lut[1]) == hex_to_rgb("#E69F00")
    assert tuple(int(x) for x in lut[2]) == hex_to_rgb("#CC79A7")

    srv = LocalWorkstationServer(PROJECT_ROOT, mode_override="local")
    base = srv.start().rstrip("/")
    try:
        r_set = _http_post(base, "/api/palette/set", {"palette_id": "tol_muted", "custom_label_colors": {"1": "#44AA99"}})
        assert r_set["ok"] is True and r_set["active_palette"] == "tol_muted"
        assert r_set["custom_label_colors"] == {"1": "#44AA99"}
        pals = json.loads(_http_get_bytes(base, "/api/palettes").decode("utf-8"))
        assert pals["active_palette"] == "tol_muted" and len(pals["palettes"]) == 5
    finally:
        srv.stop()


def test_qt_webengine_stylesheet_scoped_to_prevent_black_on_black_dialogs():
    ww = (PROJECT_ROOT / "app" / "web_window.py").read_text(encoding="utf-8")
    rd = (PROJECT_ROOT / "app" / "run_desktop.py").read_text(encoding="utf-8")
    assert 'self.web.setStyleSheet("background-color:' not in ww
    assert "QWebEngineView#medsegWebView" in ww
    assert "QColorDialog" in rd and "#1f2328" in rd

    index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    v3d_js = (PROJECT_ROOT / "frontend" / "js" / "viewer3d.js").read_text(encoding="utf-8")
    gal_js = (PROJECT_ROOT / "frontend" / "js" / "gallery3d.js").read_text(encoding="utf-8")
    assert 'data-3d-bg="#FFFFFF"' in index_html and 'id="inp-3d-bg"' in index_html
    assert 'data-gal-bg="#FFFFFF"' in index_html and 'id="gal-bg-color"' in index_html
    assert "setBackgroundColor(" in v3d_js and "setBackgroundColor(" in gal_js

    mag_js = (PROJECT_ROOT / "frontend" / "js" / "magnifier.js").read_text(encoding="utf-8")
    viewer_js = (PROJECT_ROOT / "frontend" / "js" / "viewer.js").read_text(encoding="utf-8")
    assert "ROIMagnifierOverlay" in mag_js and "roi-mag-inset" in mag_js
    assert 'data-mpr-tool="magnifier"' in index_html and 'id="btn-3d-pan"' in index_html
    assert 'data-gal-tool="pan"' in index_html and 'data-gal-tool="magnifier"' in index_html
    assert "ROIMagnifierOverlay" in viewer_js and "setPanMode(" in v3d_js and "pan3d" in gal_js


def test_anisotropic_physical_slice_aspect_ratio(tmp_path):
    """Thick-slice CT (e.g. 5mm Z vs 0.7mm X/Y) must render Coronal & Sagittal in true physical proportion."""
    import io
    from PIL import Image
    from windowing import compute_physical_slice_dims

    # Exact LPCD101 geometry check: 48 slices * 5.0mm vs 512 * 0.6894531mm -> ~348 x 512
    oh, ow = compute_physical_slice_dims(48, 512, 5.0, 0.6894531, max_dim=768)
    assert ow == 512 and 340 <= oh <= 356, f"Expected ~348x512, got {oh}x{ow}"

    # Isotropic slice stays untouched
    assert compute_physical_slice_dims(256, 256, 1.5, 1.5) == (256, 256)

    # Full GalleryManager render_slice_png check on thick-slice synthetic volume
    img_dir = tmp_path / "imagesTr"
    lbl_dir = tmp_path / "labelsTr"
    img_dir.mkdir()
    lbl_dir.mkdir()
    aff = np.diag([0.7, 0.7, 5.0, 1.0])
    vol = np.full((128, 128, 16), -800.0, dtype=np.float32)
    vol[40:88, 40:88, 4:12] = 40.0
    msk = np.zeros((128, 128, 16), dtype=np.uint8)
    msk[54:74, 54:74, 6:10] = 1
    nib.save(nib.Nifti1Image(vol, aff), str(img_dir / "THICK01_0000.nii.gz"))
    nib.save(nib.Nifti1Image(msk, aff), str(lbl_dir / "THICK01.nii.gz"))

    gm = GalleryManager(PROJECT_ROOT)
    res = gm.ingest_paths(image_dir=str(img_dir), label_dir=str(lbl_dir), max_slots=4, append=False)
    sid = res["slots"][0]["slot_id"]

    im_ax = Image.open(io.BytesIO(gm.render_slice_png(sid, plane="axial", idx=8)))
    im_co = Image.open(io.BytesIO(gm.render_slice_png(sid, plane="coronal", idx=64)))
    im_sa = Image.open(io.BytesIO(gm.render_slice_png(sid, plane="sagittal", idx=64)))
    im_co_m = Image.open(io.BytesIO(gm.render_slice_png(sid, plane="coronal", idx=64, mask_only=True)))

    assert im_ax.size == (128, 128)
    # Physical ratio = (16 * 5.0) / (128 * 0.7) = 80 / 89.6 = 0.8929 -> ~128 x 114
    assert im_co.width == 128 and 108 <= im_co.height <= 120, f"Coronal squashed: {im_co.size}"
    assert im_sa.width == 128 and 108 <= im_sa.height <= 120, f"Sagittal squashed: {im_sa.size}"
    assert im_co_m.size == im_co.size


def test_dual_screen_view_modes_wired():
    """Both Workspace and 3D Gallery must expose Dual-Screen (AX+3D, CO+3D, SA+3D) alongside Quad."""
    index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    gal_js = (PROJECT_ROOT / "frontend" / "js" / "gallery3d.js").read_text(encoding="utf-8")
    app_js = (PROJECT_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")
    gal_css = (PROJECT_ROOT / "frontend" / "css" / "gallery.css").read_text(encoding="utf-8")
    app_css = (PROJECT_ROOT / "frontend" / "css" / "app.css").read_text(encoding="utf-8")

    for mode in ("dual_axial", "dual_coronal", "dual_sagittal"):
        assert f'data-ws-layout="{mode}"' in index_html
        assert f'data-gal-mode="{mode}"' in index_html
    assert "setViewMode(" in gal_js and "gal-dual" in gal_js and ".gal-dual" in gal_css
    assert "setWorkspaceLayout(" in app_js and ".layout-dual-axial" in app_css


def test_browse_scan_pairs_and_right_case_browser(tmp_path):
    """Verify /api/browse/scan-pairs pairs image+label folders cleanly and right-drawer UI is wired."""
    import json
    import urllib.request
    from local_server import LocalWorkstationServer

    img_dir = tmp_path / "imagesTr"
    lbl_dir = tmp_path / "labelsTr_demo"
    img_dir.mkdir()
    lbl_dir.mkdir()
    aff = np.diag([1.0, 1.0, 2.0, 1.0])
    for i in range(1, 5):
        vol = np.full((32, 32, 16), -500.0, dtype=np.float32)
        nib.save(nib.Nifti1Image(vol, aff), str(img_dir / f"CASE{i:03d}_0000.nii.gz"))
        if i <= 3:
            msk = np.zeros((32, 32, 16), dtype=np.uint8)
            msk[10:20, 10:20, 5:11] = 1
            nib.save(nib.Nifti1Image(msk, aff), str(lbl_dir / f"CASE{i:03d}.nii.gz"))

    srv = LocalWorkstationServer(PROJECT_ROOT)
    base_url = srv.start().rstrip("/")
    try:
        # Auto-discover sibling label dir from image_dir alone
        req = urllib.request.Request(
            f"{base_url}/api/browse/scan-pairs",
            data=json.dumps({"image_dir": str(img_dir)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert data["ok"] is True
        assert data["total"] == 4
        assert data["paired_count"] == 3
        paired = [c for c in data["cases"] if c["has_mask"]]
        assert len(paired) == 3

        # Preview first paired case via /api/batch/preview-case (read-only: can_delete must be False)
        first = paired[0]
        req2 = urllib.request.Request(
            f"{base_url}/api/batch/preview-case",
            data=json.dumps({
                "case_id": first["id"],
                "path": first["path"],
                "mask_path": first["mask_path"],
                "batch_out_dir": first["mask_dir"],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=15) as resp2:
            pv = json.loads(resp2.read().decode("utf-8"))
        assert pv["ok"] is True and pv["has_mask"] is True and pv["can_delete"] is False

        # Clear browse session
        req3 = urllib.request.Request(
            f"{base_url}/api/browse/clear",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req3, timeout=10) as resp3:
            clr = json.loads(resp3.read().decode("utf-8"))
        assert clr["ok"] is True
    finally:
        srv.stop()

    index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    app_js = (PROJECT_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")
    for elem_id in ("right-case-browser", "sel-rb-limit", "sel-rb-filter", "inp-rb-search", "btn-rb-clear", "btn-rb-reload", "btn-browse-pairs"):
        assert elem_id in index_html
    assert "renderRightCaseBrowser(" in app_js and "clearRightCaseBrowser(" in app_js


def test_gallery_public_showcase_all_8_glb_and_mri_window_guard():
    """All 8 curated 3D gallery showcases (including thin ct_liver_vessels) MUST generate non-empty GLB & visible focus slice."""
    import io
    from PIL import Image

    gm = GalleryManager(PROJECT_ROOT)
    res = gm.load_lung_nodule_showcase(limit=8)
    assert len(res["slots"]) == 8
    for s in res["slots"]:
        sid = s["slot_id"]
        glb = gm.get_mesh_glb(sid, preset="cinematic")
        assert glb is not None and len(glb) > 500, f"3D GLB failed for {s['case_id']}"
        fx, fy, fz = s["focus_voxel"]
        png = gm.render_slice_png(sid, plane="axial", idx=fz, mask_only=(not s["has_image"]))
        arr = np.asarray(Image.open(io.BytesIO(png)))
        vis = int(np.count_nonzero(arr[..., 3] > 0 if arr.shape[-1] == 4 else arr > 10))
        assert vis > 0, f"Blank focus slice for {s['case_id']} at {s['focus_voxel']}"

    gal_js = (PROJECT_ROOT / "frontend" / "js" / "gallery3d.js").read_text(encoding="utf-8")
    assert 'String(cs.slot.modality || "CT").toUpperCase() === "CT"' in gal_js


def test_13_fast_3d_render_modes_and_2row_small_viewport_header():
    """Verify all 13 zero-latency WebGL2 render modes and 2-row compact #vp-3d header wiring."""
    index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    app_css = (PROJECT_ROOT / "frontend" / "css" / "app.css").read_text(encoding="utf-8")
    modes_js = (PROJECT_ROOT / "frontend" / "js" / "render_modes_3d.js").read_text(encoding="utf-8")
    v3d_js = (PROJECT_ROOT / "frontend" / "js" / "viewer3d.js").read_text(encoding="utf-8")
    gal_js = (PROJECT_ROOT / "frontend" / "js" / "gallery3d.js").read_text(encoding="utf-8")

    # 2-row compact #vp-3d header with background presets always visible in row 2
    assert "vp-head-3d" in index_html and "vp-3d-row-styles" in index_html and "vp-3d-row-tools" in index_html
    assert "container-type: inline-size" in app_css
    for bg_hex in ("#000000", "#FFFFFF", "#E6EBF0", "#0B1626"):
        assert f'data-3d-bg="{bg_hex}"' in index_html

    # All 13 fast WebGL2 rendering modes present in shared module + Workspace & Gallery selectors
    all_13 = [
        "cinematic", "solid", "shell", "vascular", "wireframe",
        "xray", "clay", "toon", "lesion_focus", "metallic",
        "depth", "curvature", "surface_wire",
    ]
    for mid in all_13:
        assert f'id: "{mid}"' in modes_js
        assert f'value="{mid}"' in index_html
    assert 'id="sel-3d-preset"' in index_html and 'id="sel-gal-preset"' in index_html
    assert "attachUnified3DShader" in v3d_js and "attachUnified3DShader" in gal_js
    assert "uOpacityScale" in modes_js


def test_radiology_journal_palette_and_per_class_3d_coloring():
    """Verify authentic 16-color RSNA Radiology palette parity and default per-class 3D coloring."""
    import re
    from palettes import PUBLICATION_PALETTES, DEFAULT_PALETTE_ID, color_for_label_id
    from vtk_renderer import _MATERIALS

    assert DEFAULT_PALETTE_ID == "radiology"
    py_cols = PUBLICATION_PALETTES["radiology"]["colors"]
    assert len(py_cols) == 16
    assert len(set(py_cols[:8])) == 8, "Couinaud liver segments I-VIII must have 8 distinct colors"

    # Exact parity between backend/palettes.py and frontend/js/palettes.js
    js_src = (PROJECT_ROOT / "frontend" / "js" / "palettes.js").read_text(encoding="utf-8")
    m = re.search(r"radiology\s*:\s*\{[\s\S]*?colors\s*:\s*\[([\s\S]*?)\]", js_src)
    assert m is not None
    js_cols = [c.upper() for c in re.findall(r"#[0-9A-Fa-f]{6}", m.group(1))]
    assert js_cols == [c.upper() for c in py_cols]

    # Offline VTK Couinaud liver_s1..liver_s8 materials match the RSNA Radiology palette
    for idx in range(1, 9):
        assert _MATERIALS[f"liver_s{idx}"].hex_color.upper() == color_for_label_id(idx, "radiology").upper()

    # Gallery defaults to automatic per-class coloring (by_class)
    gal_js = (PROJECT_ROOT / "frontend" / "js" / "gallery3d.js").read_text(encoding="utf-8")
    index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'this.colorMode = "by_class"' in gal_js
    assert "_usesPerClassColoring(" in gal_js and "_meshHexForSlot(" in gal_js
    assert 'data-gal-colmode="by_class"' in index_html


def test_viewer_clear_endpoint_resets_display_state(tmp_path: Path):
    """POST /api/viewer/clear MUST succeed (no HubState.get_status AttributeError) and clear volume & mask."""
    import nibabel as nib
    from local_server import LocalWorkstationServer

    img_p = tmp_path / "case_0000.nii.gz"
    msk_p = tmp_path / "case.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((12, 12, 8), dtype=np.float32), np.eye(4)), str(img_p))
    m = np.zeros((12, 12, 8), dtype=np.uint8)
    m[3:8, 3:8, 2:6] = 1
    nib.save(nib.Nifti1Image(m, np.eye(4)), str(msk_p))

    srv = LocalWorkstationServer(PROJECT_ROOT)
    base_url = srv.start().rstrip("/")
    try:
        srv.state.load_image(img_p)
        srv.state.load_mask(msk_p, label_map={1: {"key": "lv", "en": "LV", "zh": "左心室"}})
        assert srv.state.volume is not None and srv.state.mask is not None

        req = urllib.request.Request(
            f"{base_url}/api/viewer/clear",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["ok"] is True and payload["cleared"] is True
        assert srv.state.volume is None and srv.state.mask is None and srv.state.current_mask_path is None
    finally:
        srv.stop()










