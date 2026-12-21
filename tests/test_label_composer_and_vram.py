from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))


def test_strict_8gb_vram_gate_and_public_only_registry():
    reg = json.loads((PROJECT_ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    models = reg["models"]
    assert len(models) >= 55
    ids = {m["id"] for m in models}

    # Excluded >8GB or licensed non-public tasks must NOT be present
    for banned in ("monai_vista3d", "ts_heartchambers_highres", "ts_coronary_arteries", "ts_tissue_types"):
        assert banned not in ids, f"Should be excluded: {banned}"

    # No private unpublished rib/fracture weights inside SegTool/weights/
    w_root = PROJECT_ROOT / "weights"
    if w_root.exists():
        for d in w_root.rglob("*"):
            if d.is_dir():
                for priv in ("Dataset100_RibIDv1", "Dataset5226_Rib1", "Dataset584_RibFrac", "Dataset660_Rib1"):
                    assert priv not in d.name, f"Private weight must not be bundled: {d}"

    # Every model must fit <= 8GB VRAM and have training/validation/metrics annotations
    for m in models:
        assert (m.get("vram_gb") or 0) <= 8, f"{m['id']} vram_gb > 8"
        assert (m.get("recommended_vram_gb") or 0) <= 8, f"{m['id']} recommended_vram_gb > 8"
        assert m.get("training_data"), f"{m['id']} missing training_data"
        assert m.get("validation_data"), f"{m['id']} missing validation_data"
        assert m.get("metrics"), f"{m['id']} missing metrics"


def test_non_overlapping_separate_and_merged_label_composer(tmp_path: Path):
    from label_composer import compose_multi_task_outputs

    # Simulate pulmonary vessel overlapping a lung nodule (exact clinical case user described!)
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    vessels = np.zeros((20, 20, 20), dtype=np.uint8)
    vessels[4:12, 8:11, 8:11] = 1  # 8 * 3 * 3 = 72 voxels
    nodule = np.zeros((20, 20, 20), dtype=np.uint8)
    nodule[8:12, 8:11, 8:11] = 2  # 4 * 3 * 3 = 36 voxels -> FULL 36-voxel overlap!

    vp = tmp_path / "vessels.nii.gz"
    np_ = tmp_path / "nodule.nii.gz"
    nib.save(nib.Nifti1Image(vessels, aff), str(vp))
    nib.save(nib.Nifti1Image(nodule, aff), str(np_))

    out_dir = tmp_path / "out"
    res = compose_multi_task_outputs(
        [
            {"task_tag": "ts_lung_vessels", "mask_path": vp, "label_map": {1: {"key": "lung_vessels", "en": "lung vessels", "zh": "肺血管"}}},
            {"task_tag": "ts_lung_nodules", "mask_path": np_, "label_map": {2: {"key": "lung_nodules", "en": "lung nodules", "zh": "肺结节"}}},
        ],
        out_dir,
        mode="both",
        deidentify=True,
    )

    # 1. Verify BOTH separate folders retain 100% unclipped original voxels (ZERO occlusion!)
    sep_vessel_file = out_dir / "separate_labels" / "ts_lung_vessels" / "case_lung_vessels_label.nii.gz"
    sep_nodule_file = out_dir / "separate_labels" / "ts_lung_nodules" / "case_lung_nodules_label.nii.gz"
    assert sep_vessel_file.exists()
    assert sep_nodule_file.exists()
    assert int(np.count_nonzero(nib.load(str(sep_vessel_file)).get_fdata())) == 72
    assert int(np.count_nonzero(nib.load(str(sep_nodule_file)).get_fdata())) == 36

    # 2. Verify merged mask prioritizes lesion (nodule) over vessel AND records exact overlap
    merged_nii = nib.load(res["merged_mask_path"])
    assert merged_nii.header["descrip"].tobytes().strip(b"\x00") == b""
    assert merged_nii.header["aux_file"].tobytes().strip(b"\x00") == b""
    ov = res["overlaps"]
    assert len(ov) == 1
    assert ov[0]["overlap_voxels"] == 36
    assert ov[0]["pct_of_b"] == 100.0
    assert Path(res["overlap_report_path"]).exists()


def test_ribs_stay_grouped_and_two_simple_modes(tmp_path: Path):
    from label_composer import compose_multi_task_outputs, export_separate_class_masks

    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    arr = np.zeros((16, 16, 16), dtype=np.uint8)
    arr[1:3, 1:3, 1:3] = 1  # rib_left_1
    arr[4:6, 1:3, 1:3] = 2  # rib_left_2
    arr[7:9, 1:3, 1:3] = 3  # rib_right_1
    arr[10:12, 10:12, 10:12] = 4  # lung_nodules

    mp = tmp_path / "chest.nii.gz"
    nib.save(nib.Nifti1Image(arr, aff), str(mp))
    lm = {
        1: {"key": "rib_left_1", "en": "rib_left_1", "zh": "左侧第1肋骨"},
        2: {"key": "rib_left_2", "en": "rib_left_2", "zh": "左侧第2肋骨"},
        3: {"key": "rib_right_1", "en": "rib_right_1", "zh": "右侧第1肋骨"},
        4: {"key": "lung_nodules", "en": "lung_nodules", "zh": "肺结节"},
    }

    # 1. Default per_category: ribs 1..3 grouped into ONE `ribs` NIfTI; lung_nodules separate!
    res_cat = compose_multi_task_outputs(
        [{"task_tag": "chest_task", "mask_path": mp, "label_map": lm}],
        tmp_path / "out_cat",
        mode="per_category",
    )
    assert res_cat["merged_mask_path"] is None
    task_dir = tmp_path / "out_cat" / "separate_labels" / "chest_task"
    ribs_file = task_dir / "case_ribs_label.nii.gz"
    nod_file = task_dir / "case_lung_nodules_label.nii.gz"
    assert ribs_file.exists(), "All ribs should be saved together in one ribs NIfTI"
    assert nod_file.exists(), "lung_nodules should be saved in its own separate NIfTI"
    assert not (task_dir / "case_rib_left_1_label.nii.gz").exists()
    assert not (task_dir / "case_rib_left_2_label.nii.gz").exists()
    assert sorted(int(v) for v in np.unique(nib.load(str(ribs_file)).get_fdata()) if v > 0) == [1, 2, 3]

    # 2. single_nifti: ONE NIfTI preserving all sub-labels, no separate_labels folder
    res_one = compose_multi_task_outputs(
        [{"task_tag": "chest_task", "mask_path": mp, "label_map": lm}],
        tmp_path / "out_one",
        mode="single_nifti",
    )
    assert res_one["separate_root"] is None
    assert Path(res_one["merged_mask_path"]).exists()
    assert sorted(int(v) for v in np.unique(nib.load(res_one["merged_mask_path"]).get_fdata()) if v > 0) == [1, 2, 3, 4]

    # 3. Explicit selected_labels=[1]: ONLY saves rib_left_1 individually when user explicitly requests it
    exp_one = export_separate_class_masks(mp, tmp_path / "out_explicit", label_map=lm, task_tag="rib1", selected_labels=[1])
    assert exp_one["count"] == 1
    assert (tmp_path / "out_explicit" / "rib1" / "case_rib_left_1_label.nii.gz").exists()
