"""
Unattended Batch Case Scanner & Runner for 3D MedSeg Hub.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from analysis import (
    compute_clinical_biomarkers,
    compute_mask_statistics,
    export_statistics_to_csv,
    export_statistics_to_excel,
    export_statistics_to_json,
)
from case_store import CaseStore
from image_io import is_nifti_path, load_or_convert_to_nifti, scan_dicom_directory
from mesh_export import export_mask_to_meshes
from report_generator import generate_html_report
from worker_runner import execute_engine_job


def discover_cases_in_directory(root_dir: Path) -> List[Path]:
    """Find NIfTI/NRRD/MHA files and DICOM series folders under root_dir."""
    root_dir = Path(root_dir).resolve()
    if not root_dir.exists():
        return []
    found: List[Path] = []
    seen = set()
    for p in sorted(root_dir.iterdir()):
        if p.is_file() and (
            is_nifti_path(p) or p.name.lower().endswith((".nrrd", ".mha", ".mhd"))
        ):
            found.append(p)
            seen.add(str(p))
        elif p.is_dir():
            if scan_dicom_directory(p, max_depth=1):
                found.append(p)
                seen.add(str(p))
            else:
                for sub in sorted(p.iterdir()):
                    if sub.is_file() and is_nifti_path(sub) and str(sub) not in seen:
                        found.append(sub)
                        seen.add(str(sub))
    return found


def run_batch_queue(
    project_root: Path,
    app_config: Dict[str, Any],
    case_store: CaseStore,
    input_paths: List[Path],
    engine_id: str,
    task: str,
    params: Optional[Dict[str, Any]] = None,
    export_meshes: bool = False,
    generate_report: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
    worker_action: str = "infer",
) -> Dict[str, Any]:
    """Execute a batch of cases sequentially with per-case failure isolation & cohort Excel export."""
    project_root = Path(project_root).resolve()
    outputs_root = (project_root / app_config["paths"]["outputs_root"]).resolve()
    batch_id = f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
    item_ids = case_store.enqueue_batch_items(batch_id, input_paths, engine_id, task, params)

    weights_key_map = {
        "totalsegmentator": "totalsegmentator_weights",
        "cads": "cads_weights",
        "monai": "monai_weights",
        "custom_nnunet": "custom_nnunet_weights",
    }
    weights_dir = (project_root / app_config["paths"].get(weights_key_map.get(engine_id, ""), "weights")).resolve()
    src_map = {
        "totalsegmentator": app_config.get("external_codebases", {}).get("totalsegmentator_src"),
        "cads": app_config.get("external_codebases", {}).get("cads_src"),
        "monai": app_config.get("external_codebases", {}).get("monai_src"),
    }
    src_rel = src_map.get(engine_id)
    source_dir = str((project_root / src_rel).resolve()) if src_rel else None

    completed_case_ids: List[str] = []
    failed_items: List[Dict[str, str]] = []
    total = max(1, len(input_paths))

    for idx, (inp, iid) in enumerate(zip(input_paths, item_ids), start=1):
        if cancel_flag and cancel_flag():
            case_store.update_batch_item(iid, "cancelled", error_msg="Cancelled by user")
            continue

        case_store.update_batch_item(iid, "running")
        t0 = time.time()
        job_dir = outputs_root / f"{batch_id}_case{idx:03d}"
        job_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(int((idx - 1) / total * 100), f"[{idx}/{total}] 开始处理: {inp.name}")

        try:
            working_input, io_meta = load_or_convert_to_nifti(inp, job_dir / "input_converted.nii.gz")
            res_dict, exec_label = execute_engine_job(
                project_root=project_root,
                app_config=app_config,
                engine_id=engine_id,
                payload={
                    "action": worker_action,
                    "engine": engine_id,
                    "weights_dir": str(weights_dir),
                    "source_dir": source_dir,
                    "input_path": str(working_input),
                    "output_dir": str(job_dir),
                    "task": task,
                    "params": params or {},
                },
                progress_cb=lambda p, m: progress_cb(
                    int(((idx - 1) + p / 100.0) / total * 100), f"[{idx}/{total}] {m}"
                )
                if progress_cb
                else None,
            )

            pmask = res_dict.get("primary_mask_path")
            label_map = res_dict.get("label_map") or {}
            stats_rows: List[Dict[str, Any]] = []
            biomarkers: Dict[str, Any] = {}
            excel_path: Optional[Path] = None
            html_path: Optional[Path] = None
            mesh_dir: Optional[str] = None

            if pmask and Path(pmask).exists():
                stats_rows = compute_mask_statistics(
                    working_input,
                    Path(pmask),
                    label_names=label_map,
                    sub_masks=res_dict.get("sub_masks"),
                    modality=io_meta.get("modality", "CT"),
                )
                biomarkers = compute_clinical_biomarkers(
                    stats_rows,
                    working_input,
                    Path(pmask),
                    modality=io_meta.get("modality", "CT"),
                    hu_verified=bool(io_meta.get("hu_verified", False)),
                )
                meta = {
                    "应用名称": app_config.get("app_name", "3D MedSeg Hub"),
                    "病例": inp.name,
                    "分割引擎": engine_id,
                    "任务": task,
                    "模态": io_meta.get("modality", "CT"),
                    "运行环境": exec_label,
                    "clinical_disclaimer": app_config.get("clinical_disclaimer", ""),
                }
                excel_path = export_statistics_to_excel(
                    stats_rows, job_dir / "segmentation_statistics.xlsx", meta=meta, biomarkers=biomarkers
                )
                export_statistics_to_csv(stats_rows, job_dir / "segmentation_statistics.csv")
                export_statistics_to_json(stats_rows, job_dir / "segmentation_statistics.json", biomarkers=biomarkers, meta=meta)

                if export_meshes:
                    mm = export_mask_to_meshes(Path(pmask), job_dir, label_map=label_map)
                    mesh_dir = mm.get("mesh_dir")
                if generate_report:
                    html_path = generate_html_report(
                        job_dir / "clinical_report.html",
                        working_input,
                        Path(pmask),
                        stats_rows,
                        biomarkers,
                        meta,
                        wl_center=float(io_meta.get("wl_center", 40.0)),
                        wl_width=float(io_meta.get("wl_width", 400.0)),
                    )

            elapsed = round(time.time() - t0, 2)
            cid = case_store.add_case(
                {
                    "patient_id": io_meta.get("patient_id", ""),
                    "study_date": io_meta.get("study_date", ""),
                    "modality": io_meta.get("modality", "CT"),
                    "input_path": str(inp),
                    "input_name": inp.name,
                    "engine": engine_id,
                    "task": task,
                    "status": "completed",
                    "elapsed_sec": elapsed,
                    "num_structures": len(stats_rows),
                    "output_dir": str(job_dir),
                    "working_input": str(working_input),
                    "primary_mask_path": pmask or "",
                    "excel_path": str(excel_path) if excel_path else "",
                    "html_report_path": str(html_path) if html_path else "",
                    "mesh_dir": mesh_dir or "",
                    "summary": biomarkers,
                }
            )
            case_store.update_batch_item(iid, "completed", case_id=cid)
            completed_case_ids.append(cid)
        except Exception as exc:
            case_store.update_batch_item(iid, "failed", error_msg=str(exc))
            failed_items.append({"input_path": str(inp), "error": str(exc)})

    cohort_xlsx: Optional[Path] = None
    if completed_case_ids:
        cohort_xlsx = case_store.export_cohort_excel(
            completed_case_ids, outputs_root / f"{batch_id}_cohort_summary.xlsx"
        )

    if progress_cb:
        progress_cb(100, f"批处理结束：成功 {len(completed_case_ids)} 例，失败 {len(failed_items)} 例")

    return {
        "batch_id": batch_id,
        "completed_case_ids": completed_case_ids,
        "failed_items": failed_items,
        "cohort_excel_path": str(cohort_xlsx) if cohort_xlsx else None,
    }
