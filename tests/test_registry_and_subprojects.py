from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))


def test_release_tools_validate_passes():
    import release_tools

    errors = release_tools.validate_ecosystem()
    assert errors == [], f"Validation errors: {errors}"


def test_four_subprojects_present_and_bilingual():
    for sp in ("totalsegmentator", "cads", "monai", "nnunet_v2"):
        d = PROJECT_ROOT / "subprojects" / sp
        assert (d / "manifest.json").is_file()
        assert (d / "release.json").is_file()
        assert (d / "label_map.json").is_file()
        assert (d / "README.md").is_file()

    ts_lm = json.loads((PROJECT_ROOT / "subprojects" / "totalsegmentator" / "label_map.json").read_text(encoding="utf-8"))
    assert len(ts_lm["tasks"]["total"]) == 117
    assert len(ts_lm["tasks"]["total_mr"]) == 50
    assert ts_lm["tasks"]["total"]["5"]["en"] == "liver"
    assert "肝" in ts_lm["tasks"]["total"]["5"]["zh"]

    cads_lm = json.loads((PROJECT_ROOT / "subprojects" / "cads" / "label_map.json").read_text(encoding="utf-8"))
    assert len(cads_lm["global_labels"]) == 167
    for tid in ("551", "552", "553", "554", "555", "556", "557", "558", "559"):
        assert tid in cads_lm["tasks"]
        assert tid in cads_lm["task_to_global"]
        assert len(cads_lm["tasks"][tid]) == len(cads_lm["task_to_global"][tid])

    monai_lm = json.loads((PROJECT_ROOT / "subprojects" / "monai" / "label_map.json").read_text(encoding="utf-8"))
    assert len(monai_lm["tasks"]["wholeBody_ct_segmentation"]) == 104
    assert "vista3d" in monai_lm["tasks"]


def test_registry_models_v2_structure():
    reg = json.loads((PROJECT_ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    assert reg["schema_version"] == "3.2"
    by_id = {m["id"]: m for m in reg["models"]}
    assert "ts_total" in by_id
    assert len(by_id["ts_total"]["required_task_ids"]) == 5
    assert by_id["ts_total"]["required_task_ids"] == [831, 832, 833, 834, 835]
    assert "monai_wholebody_ct" in by_id
    assert "monai_spleen_ct" in by_id
    for tid in range(551, 560):
        assert f"cads_{tid}" in by_id
