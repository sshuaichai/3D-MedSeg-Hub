from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import openpyxl
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_runtime_manager_discovers_host_hardware():
    from runtime_manager import detect_host_hardware, resolve_engine_python

    hw = detect_host_hardware()
    assert hw["cpu_cores"] >= 1
    assert hw["ram_total_gb"] > 0
    # Ensure resolution always returns an existing executable
    info = resolve_engine_python("custom_nnunet", cache_path=PROJECT_ROOT / "cache" / "runtime_probe.json")
    assert Path(info["executable"]).exists()


def test_subprocess_runner_ndjson_and_cancel(tmp_path: Path):
    from worker_runner import SubprocessEngineRunner

    runner = SubprocessEngineRunner(PROJECT_ROOT)
    events = []
    res = runner.run_job(
        python_executable=sys.executable,
        payload={
            "action": "mock_infer",
            "engine": "custom_nnunet",
            "weights_dir": str(tmp_path),
            "input_path": str(tmp_path / "in.nii.gz"),
            "output_dir": str(tmp_path / "out"),
            "task": "mock",
            "params": {"steps": 3, "delay_sec": 0.02},
        },
        progress_cb=lambda p, m: events.append((p, m)),
    )
    assert res["metadata"]["mock"] is True
    assert len(events) == 3

    # Cancellation test
    runner2 = SubprocessEngineRunner(PROJECT_ROOT)
    timer = threading.Timer(0.25, runner2.cancel)
    timer.start()
    try:
        with pytest.raises(RuntimeError, match="取消"):
            runner2.run_job(
                python_executable=sys.executable,
                payload={
                    "action": "mock_infer",
                    "engine": "custom_nnunet",
                    "weights_dir": str(tmp_path),
                    "input_path": str(tmp_path / "in.nii.gz"),
                    "output_dir": str(tmp_path / "out"),
                    "task": "mock",
                    "params": {"steps": 20, "delay_sec": 0.2},
                },
            )
    finally:
        timer.cancel()


def test_case_store_and_batch_runner(tmp_path: Path):
    from batch_runner import discover_cases_in_directory, run_batch_queue
    from case_store import CaseStore

    store = CaseStore(tmp_path / "cases.db")
    cid = store.add_case(
        {
            "patient_id": "P001",
            "modality": "CT",
            "input_path": str(tmp_path / "a.nii.gz"),
            "input_name": "a.nii.gz",
            "engine": "totalsegmentator",
            "task": "total",
            "status": "completed",
            "num_structures": 5,
            "summary": {"total_segmented_volume_ml": 123.4},
        }
    )
    assert store.get_case(cid)["patient_id"] == "P001"
    assert len(store.list_cases(search_query="P001")) == 1

    cohort_p = store.export_cohort_excel(None, tmp_path / "cohort.xlsx")
    wb = openpyxl.load_workbook(cohort_p)
    assert "队列病例汇总" in wb.sheetnames

    # Batch discovery + mock batch run
    data_dir = tmp_path / "batch_in"
    data_dir.mkdir()
    c1 = data_dir / "case1.nii.gz"
    nib.save(nib.Nifti1Image(np.full((12, 12, 12), -500.0, dtype=np.float32), np.eye(4)), str(c1))
    found = discover_cases_in_directory(data_dir)
    assert c1 in found

    cfg = {
        "app_name": "3D MedSeg Hub",
        "execution_mode": "local_subprocess",
        "paths": {"outputs_root": str(tmp_path / "outs"), "custom_nnunet_weights": str(tmp_path / "w")},
        "external_codebases": {},
        "engine_runtimes": {"custom_nnunet": sys.executable},
        "clinical_disclaimer": "test",
    }
    bres = run_batch_queue(
        project_root=PROJECT_ROOT,
        app_config=cfg,
        case_store=store,
        input_paths=found,
        engine_id="custom_nnunet",
        task="mock",
        params={"steps": 1, "delay_sec": 0.01},
        export_meshes=False,
        generate_report=False,
        worker_action="mock_infer",
    )
    assert len(bres["completed_case_ids"]) == 1
    assert bres["cohort_excel_path"] and Path(bres["cohort_excel_path"]).exists()
    assert store.delete_case(cid) is True
