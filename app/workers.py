"""
Background QThread workers for isolated segmentation, batch processing, mesh export, and weight downloads.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PySide6.QtCore import QThread, Signal


class SegmentationWorker(QThread):
    """Runs isolated subprocess segmentation + 3D morphometry + optional mesh/report + SQLite archive."""

    progress_changed = Signal(int, str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        project_root: Path,
        engine_id: str,
        weights_dir: Path,
        source_dir: Optional[Path],
        input_path: Path,
        output_dir: Path,
        task: str,
        params: Dict[str, Any],
        app_config: Dict[str, Any],
        case_store=None,
        series_uid: Optional[str] = None,
        compute_stats: bool = True,
        export_meshes: bool = False,
        generate_report: bool = True,
    ):
        super().__init__()
        self.project_root = Path(project_root).resolve()
        self.engine_id = engine_id
        self.weights_dir = Path(weights_dir).resolve()
        self.source_dir = Path(source_dir).resolve() if source_dir else None
        self.input_path = Path(input_path).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.task = task
        self.params = params
        self.app_config = app_config
        self.case_store = case_store
        self.series_uid = series_uid
        self.compute_stats = compute_stats
        self.export_meshes = export_meshes
        self.generate_report = generate_report
        self._runner = None

    def cancel(self) -> None:
        if self._runner is not None:
            self._runner.cancel()

    def run(self) -> None:
        t0 = time.time()
        try:
            from analysis import (
                compute_clinical_biomarkers,
                compute_mask_statistics,
                export_statistics_to_csv,
                export_statistics_to_excel,
                export_statistics_to_json,
            )
            from image_io import load_or_convert_to_nifti
            from mesh_export import export_mask_to_meshes
            from report_generator import generate_html_report
            from worker_runner import execute_engine_job

            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.progress_changed.emit(4, "正在识别影像格式与模态...")
            working_input, io_meta = load_or_convert_to_nifti(
                self.input_path,
                self.output_dir / "input_converted.nii.gz",
                series_uid=self.series_uid,
            )
            modality = str(io_meta.get("modality", "CT"))
            exec_mode = str(self.app_config.get("execution_mode", "docker")).lower()
            self.progress_changed.emit(
                7,
                f"正在通过 {'Docker 隔离容器' if exec_mode == 'docker' else '本地子进程'} 调度 {self.engine_id}...",
            )

            def _set_runner(r) -> None:
                self._runner = r

            res, exec_label = execute_engine_job(
                project_root=self.project_root,
                app_config=self.app_config,
                engine_id=self.engine_id,
                payload={
                    "action": "infer",
                    "engine": self.engine_id,
                    "weights_dir": str(self.weights_dir),
                    "source_dir": str(self.source_dir) if self.source_dir else None,
                    "input_path": str(working_input),
                    "output_dir": str(self.output_dir),
                    "task": self.task,
                    "params": self.params,
                },
                progress_cb=lambda p, m: self.progress_changed.emit(int(p), str(m)),
                on_runner_created=_set_runner,
            )

            pmask = res.get("primary_mask_path")
            label_map = {int(k): v for k, v in (res.get("label_map") or {}).items()}
            stats_rows: List[Dict[str, Any]] = []
            biomarkers: Dict[str, Any] = {}
            excel_path: Optional[str] = None
            html_path: Optional[str] = None
            mesh_dir: Optional[str] = None

            if self.compute_stats and pmask and Path(pmask).exists():
                self.progress_changed.emit(92, "正在计算 3D 形态学指标与临床衍生指标...")
                stats_rows = compute_mask_statistics(
                    working_input,
                    Path(pmask),
                    label_names=label_map,
                    sub_masks=res.get("sub_masks"),
                    modality=modality,
                )
                biomarkers = compute_clinical_biomarkers(
                    stats_rows,
                    working_input,
                    Path(pmask),
                    modality=modality,
                    hu_verified=bool(io_meta.get("hu_verified", False)),
                )
                meta = {
                    "应用名称": self.app_config.get("app_name", "3D MedSeg Hub"),
                    "版本": self.app_config.get("version", "2.0.0"),
                    "病例文件": self.input_path.name,
                    "模态": modality,
                    "分割引擎": self.engine_id,
                    "任务": self.task,
                    "执行环境": exec_label,
                    "参数": self.params,
                    "clinical_disclaimer": self.app_config.get("clinical_disclaimer", ""),
                }
                xlsx = export_statistics_to_excel(
                    stats_rows,
                    self.output_dir / "segmentation_statistics.xlsx",
                    meta=meta,
                    biomarkers=biomarkers,
                )
                export_statistics_to_csv(stats_rows, self.output_dir / "segmentation_statistics.csv")
                export_statistics_to_json(stats_rows, self.output_dir / "segmentation_statistics.json", biomarkers=biomarkers, meta=meta)
                excel_path = str(xlsx)

                if self.export_meshes:
                    self.progress_changed.emit(95, "正在导出 3D 表面网格 (STL/OBJ)...")
                    mm = export_mask_to_meshes(Path(pmask), self.output_dir, label_map=label_map)
                    mesh_dir = mm.get("mesh_dir")

                if self.generate_report:
                    self.progress_changed.emit(97, "正在生成临床 HTML 图文报告...")
                    rp = generate_html_report(
                        self.output_dir / "clinical_report.html",
                        working_input,
                        Path(pmask),
                        stats_rows,
                        biomarkers,
                        meta,
                        wl_center=float(io_meta.get("wl_center", 40.0)),
                        wl_width=float(io_meta.get("wl_width", 400.0)),
                    )
                    html_path = str(rp)

            elapsed = round(time.time() - t0, 2)
            case_id: Optional[str] = None
            if self.case_store is not None:
                case_id = self.case_store.add_case(
                    {
                        "patient_id": io_meta.get("patient_id", ""),
                        "study_date": io_meta.get("study_date", ""),
                        "modality": modality,
                        "input_path": str(self.input_path),
                        "input_name": self.input_path.name,
                        "engine": self.engine_id,
                        "task": self.task,
                        "status": "completed",
                        "elapsed_sec": elapsed,
                        "num_structures": len(stats_rows),
                        "output_dir": str(self.output_dir),
                        "working_input": str(working_input),
                        "primary_mask_path": pmask or "",
                        "excel_path": excel_path or "",
                        "html_report_path": html_path or "",
                        "mesh_dir": mesh_dir or "",
                        "summary": biomarkers,
                    }
                )

            self.progress_changed.emit(100, f"全部完成（耗时 {elapsed}s）")
            self.finished_ok.emit(
                {
                    "case_id": case_id,
                    "working_input": str(working_input),
                    "io_meta": io_meta,
                    "output_dir": str(self.output_dir),
                    "primary_mask_path": pmask,
                    "mask_files": res.get("mask_files", []),
                    "label_map": label_map,
                    "stats": stats_rows,
                    "biomarkers": biomarkers,
                    "warnings": res.get("warnings", []),
                    "excel_path": excel_path,
                    "html_report_path": html_path,
                    "mesh_dir": mesh_dir,
                    "elapsed_sec": elapsed,
                }
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class BatchSegmentationWorker(QThread):
    """Unattended batch queue worker."""

    progress_changed = Signal(int, str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        project_root: Path,
        app_config: Dict[str, Any],
        case_store,
        input_paths: List[Path],
        engine_id: str,
        task: str,
        params: Dict[str, Any],
        export_meshes: bool = False,
        generate_report: bool = True,
    ):
        super().__init__()
        self.project_root = project_root
        self.app_config = app_config
        self.case_store = case_store
        self.input_paths = input_paths
        self.engine_id = engine_id
        self.task = task
        self.params = params
        self.export_meshes = export_meshes
        self.generate_report = generate_report
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            from batch_runner import run_batch_queue

            res = run_batch_queue(
                project_root=self.project_root,
                app_config=self.app_config,
                case_store=self.case_store,
                input_paths=self.input_paths,
                engine_id=self.engine_id,
                task=self.task,
                params=self.params,
                export_meshes=self.export_meshes,
                generate_report=self.generate_report,
                progress_cb=lambda p, m: self.progress_changed.emit(int(p), str(m)),
                cancel_flag=lambda: self._cancel,
            )
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class MeshExportWorker(QThread):
    """Exports STL/OBJ meshes or individual binary masks without blocking the UI."""

    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        mask_path: Path,
        output_dir: Path,
        label_map: Optional[Dict[int, Dict[str, str]]] = None,
        mode: str = "meshes",
        selected_labels: Optional[List[int]] = None,
    ):
        super().__init__()
        self.mask_path = Path(mask_path)
        self.output_dir = Path(output_dir)
        self.label_map = label_map
        self.mode = mode
        self.selected_labels = selected_labels

    def run(self) -> None:
        try:
            if self.mode == "binary":
                from mesh_export import export_binary_masks

                files = export_binary_masks(
                    self.mask_path, self.output_dir, label_map=self.label_map, selected_labels=self.selected_labels
                )
                self.finished_ok.emit({"mode": "binary", "count": len(files), "dir": str(self.output_dir / "binary_masks")})
            else:
                from mesh_export import export_mask_to_meshes

                manifest = export_mask_to_meshes(
                    self.mask_path,
                    self.output_dir,
                    label_map=self.label_map,
                    formats=("stl", "obj"),
                    selected_labels=self.selected_labels,
                )
                self.finished_ok.emit({"mode": "meshes", **manifest})
        except Exception as exc:
            self.failed.emit(str(exc))


class WeightDownloadWorker(QThread):
    """Background weight download worker."""

    progress_changed = Signal(int, str)
    finished_ok = Signal(str, str)
    failed = Signal(str, str)

    def __init__(self, weight_manager, model_id: str, mirror_prefix: str = ""):
        super().__init__()
        self.weight_manager = weight_manager
        self.model_id = model_id
        self.mirror_prefix = mirror_prefix

    def run(self) -> None:
        try:
            out_dir = self.weight_manager.download_model(
                self.model_id,
                mirror_prefix=self.mirror_prefix,
                progress_cb=lambda p, m: self.progress_changed.emit(int(p), str(m)),
            )
            self.finished_ok.emit(self.model_id, str(out_dir))
        except Exception as exc:
            self.failed.emit(self.model_id, str(exc))
