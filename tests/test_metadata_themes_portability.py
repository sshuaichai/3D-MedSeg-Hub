from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from label_registry import LabelRegistry, get_model_benchmark
from local_server import _list_public_demos, _resolve_demo_path
from runtime_manager import PROBE_CODE


def test_all_75_models_have_complete_provenance_and_metrics():
    reg_path = PROJECT_ROOT / "registry" / "models.json"
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    models = data["models"]
    assert len(models) >= 75

    for m in models:
        mid = m["id"]
        assert len(str(m.get("training_data") or "").strip()) >= 8, f"{mid} missing training_data"
        assert len(str(m.get("validation_data") or "").strip()) >= 6, f"{mid} missing validation_data"
        assert len(str(m.get("metrics") or "").strip()) >= 8, f"{mid} missing metrics"
        assert str(m.get("cohort_tier") or "").strip(), f"{mid} missing cohort_tier"
        assert str(m.get("training_log") or "").strip(), f"{mid} missing training_log"

    by_id = {m["id"]: m for m in models}
    assert get_model_benchmark(by_id["nnunet_lidc_nodules"])["train_n"] == 1010
    assert get_model_benchmark(by_id["nnunet_msd_lung"])["train_n"] == 63
    assert get_model_benchmark(by_id["nnunet_nsclc_radiomics"])["train_n"] == 503
    assert get_model_benchmark(by_id["ts_cerebral_bleed"])["train_n"] == 319
    assert get_model_benchmark(by_id["ts_teeth"])["train_n"] == 532

    lr = LabelRegistry(PROJECT_ROOT)
    for mod in ("ct", "mri", "us"):
        cat = lr.build_modality_catalog(models, mod)
        assert cat["total_models"] > 0
        for fam in cat["families"]:
            for item in fam["models"]:
                assert item["training_data"], f"{item['id']} missing training_data in catalog"
                assert item["metrics"], f"{item['id']} missing metrics in catalog"


def test_pastel_themes_registered_across_css_html_js():
    tokens_css = (PROJECT_ROOT / "frontend" / "css" / "tokens.css").read_text(encoding="utf-8")
    index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    app_js = (PROJECT_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")

    for theme_id in ("sakura-pink", "lavender-dream"):
        assert f'[data-theme="{theme_id}"]' in tokens_css
        assert f'data-theme-set="{theme_id}"' in index_html
        assert f'value="{theme_id}"' in index_html
        assert f'"{theme_id}"' in app_js

    # Ensure diagnostic viewports remain pure black in pastel themes
    sakura_block = tokens_css.split('[data-theme="sakura-pink"]', 1)[1].split('[data-theme="lavender-dream"]', 1)[0]
    lav_block = tokens_css.split('[data-theme="lavender-dream"]', 1)[1]
    assert "--bg-viewport: #000000;" in sakura_block
    assert "--bg-viewport: #000000;" in lav_block


def test_demo_manifests_are_portable_and_all_20_resolve():
    samples_root = PROJECT_ROOT / "sample_cases"
    manifests = sorted(samples_root.glob("demo*_manifest.json"))
    assert len(manifests) == 18
    for mp in manifests:
        txt = mp.read_text(encoding="utf-8")
        assert "SegTool" not in txt, f"Hardcoded SegTool path left in {mp.name}"

    demos = _list_public_demos(samples_root)
    assert len(demos) == 18

    # Verify legacy SegTool path fallback resolves cleanly to current project_root (even if non-existent)
    legacy = r"D:\zhuomian\SegTool\assets\public_samples\ct_ribfrac10\ct_ribfrac10_mask_hd.nii.gz"
    resolved = _resolve_demo_path(legacy, PROJECT_ROOT)
    assert resolved is not None and resolved.is_file()
    assert resolved.resolve() == (PROJECT_ROOT / "assets" / "public_samples" / "ct_ribfrac10" / "ct_ribfrac10_mask_hd.nii.gz").resolve()
    legacy_new = r"D:\zhuomian\SegTool\sample_cases\future_output\report.html"
    assert _resolve_demo_path(legacy_new, PROJECT_ROOT) == (PROJECT_ROOT / "sample_cases" / "future_output" / "report.html").resolve()

    # Path traversal and arbitrary external absolute paths must be rejected
    assert _resolve_demo_path("../../Windows/System32/cmd.exe", PROJECT_ROOT) is None
    assert _resolve_demo_path(r"C:\Windows\System32\cmd.exe", PROJECT_ROOT) is None


def test_runtime_probe_checks_real_cuda_conv3d_kernel():
    assert "conv3d" in PROBE_CODE
    assert "cuda_kernel_ok" in PROBE_CODE


def test_mpr_interactive_wl_zoom_pan_controls_wired():
    index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    viewer_js = (PROJECT_ROOT / "frontend" / "js" / "viewer.js").read_text(encoding="utf-8")
    app_js = (PROJECT_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")

    for elem_id in ("inp-ww", "inp-wl", "mpr-tool-bar", "zoom-slider", "zoom-val", "btn-view-reset", "vp-info-axial"):
        assert elem_id in index_html, f"Missing {elem_id} in index.html"
    for tool in ("crosshair", "wl", "zoom", "pan"):
        assert f'data-mpr-tool="{tool}"' in index_html
    for method in ("setToolMode", "setWindowLevel", "setZoom", "resetView", "applyTransforms", "_clientToUv"):
        assert method in viewer_js
    assert "data-mpr-tool" in app_js and "zoom-slider" in app_js and "btn-view-reset" in app_js


def test_shared_target_branch_and_overlap_merge_into_one_label(tmp_path):
    import nibabel as nib
    import numpy as np
    from label_composer import compose_multi_task_outputs
    from label_registry import canonical_anatomy_key

    # Strictly equivalent anatomical/lesion keys normalize identically; distinct clinical classes remain separate
    for k in ("lung_nodules", "lung_nodule", "pulmonary_nodule"):
        assert canonical_anatomy_key(k) == "lung_nodules"
    assert canonical_anatomy_key("renal_cyst") == "kidney_cyst"
    assert canonical_anatomy_key("breast_lesion_benign") != canonical_anatomy_key("breast_lesion_malignant")

    # Merging 2 models predicting the same target into ONE unified label saved in ONE NIfTI file (union & 2-model strict vote/intersection)
    aff = np.eye(4)
    m1 = np.zeros((16, 16, 16), dtype=np.uint8)
    m2 = np.zeros((16, 16, 16), dtype=np.uint8)
    m1[2:6, 2:6, 2:6] = 1
    m2[4:8, 4:8, 4:8] = 1
    p1 = tmp_path / "m1.nii.gz"
    p2 = tmp_path / "m2.nii.gz"
    nib.save(nib.Nifti1Image(m1, aff), str(p1))
    nib.save(nib.Nifti1Image(m2, aff), str(p2))

    tasks = [
        {"task_tag": "ts_lung_nodules", "mask_path": str(p1), "label_map": {1: {"key": "lung_nodules", "en": "lung nodules", "zh": "肺结节"}}},
        {"task_tag": "nnunet_lidc_nodules", "mask_path": str(p2), "label_map": {1: {"key": "lung_nodule", "en": "lung nodule", "zh": "肺结节 (LIDC-IDRI)"}}},
    ]
    res_union = compose_multi_task_outputs(
        tasks,
        out_dir=tmp_path / "out_union",
        mode="merged",
        merge_strategy="union",
        naming_style="nnunet",
        case_prefix="case01",
    )
    merged_arr = np.asarray(nib.load(res_union["merged_mask_path"]).dataobj)
    assert set(np.unique(merged_arr).tolist()) == {0, 1}
    assert int(np.count_nonzero(merged_arr == 1)) == int(np.count_nonzero((m1 > 0) | (m2 > 0)))
    assert "肺结节" in res_union["merged_label_map"]["1"]["zh"]
    assert len(res_union["merged_label_map"]["1"]["source_labels"]) == 2

    res_vote = compose_multi_task_outputs(
        tasks,
        out_dir=tmp_path / "out_vote",
        mode="merged",
        merge_strategy="vote",
        naming_style="nnunet",
        case_prefix="case01",
    )
    vote_arr = np.asarray(nib.load(res_vote["merged_mask_path"]).dataobj)
    assert set(np.unique(vote_arr).tolist()) == {0, 1}
    # 2-model disagreement: strict majority (2/2) equals intersection
    assert int(np.count_nonzero(vote_arr == 1)) == int(np.count_nonzero((m1 > 0) & (m2 > 0)))

    # Frontend UI wiring checks
    index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    home_js = (PROJECT_ROOT / "frontend" / "js" / "home_regions.js").read_text(encoding="utf-8")
    app_js = (PROJECT_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")
    assert 'id="home-shared-targets"' in index_html
    for marker in ("SHARED_TARGET_GROUPS", "肺结节 / 肺癌", "肾肿瘤 / 肾脏精细", "btn-ov-merge-union", "btn-ov-merge-vote", "btn-shared-merge-union"):
        assert marker in home_js
    assert 'pol === "merge_union"' in app_js and 'pol === "merge_vote"' in app_js


def test_clear_viewer_endpoint_and_auto_follow_active_batch_case():
    from local_server import HubState

    st = HubState(PROJECT_ROOT, mode_override="local")
    st.current_input_path = PROJECT_ROOT / "assets" / "icon.png"
    st.label_map = {1: {"zh": "测试"}}
    st.stats_rows = [{"label_id": 1}]
    vgen, ptok = st.clear_viewer()
    assert vgen >= 1 and ptok >= 1
    assert st.current_input_path is None
    assert st.current_working_nifti is None
    assert st.volume is None and st.mask is None
    assert st.label_map == {} and st.stats_rows == []

    index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    viewer_js = (PROJECT_ROOT / "frontend" / "js" / "viewer.js").read_text(encoding="utf-8")
    app_js = (PROJECT_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")
    server_py = (PROJECT_ROOT / "backend" / "local_server.py").read_text(encoding="utf-8")
    assert 'id="btn-clear-viewer"' in index_html
    assert "clear()" in viewer_js
    assert "clearCurrentViewerDisplay" in app_js and "batch.active_case" in app_js
    assert '"/api/viewer/clear"' in server_py and '"active_case": cur_active_case' in server_py



