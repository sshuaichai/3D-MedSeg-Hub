from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import BaseSegEngine, InferenceResult, ProgressCallback


class TotalSegmentatorEngine(BaseSegEngine):
    """TotalSegmentator v3/v2 独立适配器：所有权重强制隔离在 SegTool/weights/totalsegmentator。"""

    engine_id = "totalsegmentator"
    subproject_name = "totalsegmentator"
    display_name = "TotalSegmentator v3"

    def _inject_env(self) -> None:
        os.environ["TOTALSEG_HOME_DIR"] = str(self.weights_dir)
        os.environ["TOTALSEG_WEIGHTS_PATH"] = str(self.weights_dir)
        os.environ["nnUNet_raw"] = str(self.weights_dir)
        os.environ["nnUNet_preprocessed"] = str(self.weights_dir)
        os.environ["nnUNet_results"] = str(self.weights_dir)
        ext_dir = str((Path(__file__).resolve().parent / "nnunet_ext_trainers").resolve())
        cur_ext = os.environ.get("nnUNet_extTrainer", "").strip()
        parts = [p for p in cur_ext.split(os.pathsep) if p.strip()]
        if ext_dir not in parts:
            parts.append(ext_dir)
            os.environ["nnUNet_extTrainer"] = os.pathsep.join(parts)

        if self.source_dir and self.source_dir.exists():
            src_str = str(self.source_dir)
            if src_str not in sys.path:
                sys.path.insert(0, src_str)

    def is_available(self) -> Dict[str, Any]:
        self._inject_env()
        try:
            import totalsegmentator  # noqa: F401
            from totalsegmentator.python_api import totalsegmentator as _api  # noqa: F401

            return {
                "available": True,
                "engine": self.engine_id,
                "weights_dir": str(self.weights_dir),
                "source": str(self.source_dir) if self.source_dir else "site-packages",
            }
        except Exception as exc:
            return {
                "available": False,
                "engine": self.engine_id,
                "weights_dir": str(self.weights_dir),
                "error": str(exc),
            }

    def get_label_map(self, task: str) -> Dict[int, Dict[str, str]]:
        return super().get_label_map("total" if task == "total_v3" else task)

    def _task_folder_exists(self, task_id: int) -> bool:
        tid = int(task_id)
        prefixes = (
            f"Dataset{tid}_",
            f"Dataset{tid:03d}_",
            f"Task{tid:03d}_",
            f"Task{tid}_",
        )
        for child in self.weights_dir.iterdir():
            if child.is_dir() and child.name.startswith(prefixes):
                if any(child.rglob("*.pth")) or any(child.rglob("plans.json")) or any(child.iterdir()):
                    return True
        return False

    def check_model_installed(self, model_entry: Dict[str, Any]) -> bool:
        if not self.weights_dir.exists():
            return False

        # Strictly verify ALL required sub-model task IDs (e.g., 291-295 for 1.5mm total)
        required_ids: List[int] = [int(x) for x in (model_entry.get("required_task_ids") or [])]
        if required_ids:
            return all(self._task_folder_exists(tid) for tid in required_ids)

        expected_folders: List[str] = list(model_entry.get("expected_folders") or [])
        if expected_folders:
            return all(
                (self.weights_dir / folder).is_dir() and any((self.weights_dir / folder).iterdir())
                for folder in expected_folders
            )

        expected = model_entry.get("expected_folder")
        if expected:
            ep = self.weights_dir / expected
            if ep.is_dir() and any(ep.iterdir()):
                return True

        task_id = model_entry.get("task_id")
        if task_id is not None:
            tid = int(task_id)
            if tid == 291:
                return all(self._task_folder_exists(t) for t in (291, 292, 293, 294, 295))
            if tid == 850:
                return all(self._task_folder_exists(t) for t in (850, 851))
            if tid == 831:
                return all(self._task_folder_exists(t) for t in (831, 832, 833, 834, 835))
            if tid == 778:
                return all(self._task_folder_exists(t) for t in (778, 779))
            return self._task_folder_exists(tid)
        return False

    def download_model(
        self,
        model_entry: Dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
        mirror_prefix: str = "",
        cancel_check: Optional[Any] = None,
    ) -> Path:
        self._inject_env()
        import json
        import os
        from download_utils import download_file_atomic
        from .base import safe_extract_zip

        required_ids: List[int] = [int(x) for x in (model_entry.get("required_task_ids") or [])]
        task_id = model_entry.get("task_id")
        if not required_ids:
            if task_id is None:
                raise ValueError(f"模型 {model_entry.get('id')} 缺少 task_id")
            tid = int(task_id)
            if tid == 291:
                required_ids = [291, 292, 293, 294, 295]
            elif tid == 850:
                required_ids = [850, 851]
            elif tid == 831:
                required_ids = [831, 832, 833, 834, 835]
            elif tid == 778:
                required_ids = [778, 779]
            else:
                required_ids = [tid]

        if progress_cb:
            progress_cb(6, f"准备下载 TotalSegmentator 权重 {required_ids} 到 {self.weights_dir}")

        url_map_p = (self.project_root / "registry" / "totalseg_urls.json") if self.project_root else None
        url_map: Dict[str, Any] = {}
        if url_map_p and url_map_p.exists():
            try:
                url_map = json.loads(url_map_p.read_text(encoding="utf-8"))
            except Exception:
                url_map = {}

        self.weights_dir.mkdir(parents=True, exist_ok=True)
        total_n = len(required_ids)
        for idx, tid in enumerate(required_ids, start=1):
            if self._task_folder_exists(tid):
                if progress_cb:
                    progress_cb(int(10 + 88 * idx / total_n), f"Task {tid} 本地已存在，跳过 ({idx}/{total_n})")
                continue
            info = url_map.get(str(tid))
            pct_start = int(8 + 88 * (idx - 1) / total_n)
            pct_span = max(8, int(88 / total_n))
            if info and info.get("url"):
                url = info["url"]
                tmp_zip = self.weights_dir / f".tmp_ts_{tid}_{os.getpid()}.zip"
                try:
                    download_file_atomic(
                        url,
                        tmp_zip,
                        mirror_prefix=mirror_prefix,
                        progress_cb=progress_cb,
                        cancel_check=cancel_check,
                        pct_start=pct_start,
                        pct_end=min(96, pct_start + int(pct_span * 0.85)),
                        timeout=300,
                        label=f"Task {tid} ({idx}/{total_n})",
                    )
                    if progress_cb:
                        progress_cb(min(98, pct_start + int(pct_span * 0.90)), f"正在解压 Task {tid} 到隔离目录...")
                    safe_extract_zip(tmp_zip, self.weights_dir)
                finally:
                    if tmp_zip.exists():
                        tmp_zip.unlink(missing_ok=True)
            else:
                from totalsegmentator.libs import download_pretrained_weights

                if progress_cb:
                    progress_cb(pct_start, f"正在拉取 TotalSegmentator 子权重 Task {tid} ({idx}/{total_n})...")
                download_pretrained_weights(tid)

        if progress_cb:
            progress_cb(100, f"TotalSegmentator 权重 {required_ids} 已安装至隔离目录，可离线运行")
        return self.weights_dir

    def run_inference(
        self,
        input_path: Path,
        output_dir: Path,
        task: str = "total",
        params: Optional[Dict[str, Any]] = None,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> InferenceResult:
        self._inject_env()
        params = params or {}
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        if progress_cb:
            progress_cb(8, f"初始化 TotalSegmentator 引擎（任务: {task}）...")

        from totalsegmentator.python_api import totalsegmentator
        import inspect

        fast = bool(params.get("fast", False))
        fastest = bool(params.get("fastest", False))
        device = str(params.get("device", "gpu"))
        roi_subset_raw = params.get("roi_subset") or None
        effective_task = str(task or "total_v3")
        fallback_from: Optional[str] = None
        # If running in an older TotalSegmentator env that does not yet register "total_v3",
        # verify v2 weights exist and explicitly disclose fallback instead of silently substituting.
        if effective_task == "total_v3":
            has_v3_api = True
            try:
                api_src = inspect.getsource(totalsegmentator)
                has_v3_api = "total_v3" in api_src
            except Exception:
                has_v3_api = True
            if not has_v3_api:
                v2_ready = self._task_folder_exists(297) if fast else all(
                    self._task_folder_exists(t) for t in (291, 292, 293, 294, 295)
                )
                if not v2_ready:
                    raise RuntimeError(
                        "当前 Python 环境中的 TotalSegmentator 版本尚不支持 total_v3，且本地缺少 v2 兼容权重。"
                        "请升级 TotalSegmentator（pip install -U TotalSegmentator>=2.15）以直接运行本地已就绪的 v3 权重 (Dataset831-836)。"
                    )
                fallback_from = "total_v3"
                effective_task = "total"
                if progress_cb:
                    progress_cb(
                        12,
                        "提示：当前环境 TotalSegmentator 版本较旧不支持 total_v3，已显式回退至兼容任务 total (v2 权重)；升级 TotalSegmentator 可启用 v3。",
                    )
        import tempfile
        import shutil

        # TotalSegmentator python_api supports roi_subset natively on whole-body total/total_v3/total_mr;
        # for focused subtasks, pass None and let caller filter the predicted mask safely.
        ts_roi_subset = roi_subset_raw if (roi_subset_raw and effective_task in ("total", "total_v3", "total_mr")) else None
        ml_output = output_dir / "segmentation_multilabel.nii.gz"
        if ml_output.exists():
            ml_output.unlink(missing_ok=True)

        if progress_cb:
            progress_cb(20, f"正在执行 3D nnU-Net 分割推理（实际任务: {effective_task}，首次加载可能需要 10-30 秒）...")

        run_tmp_dir = Path(tempfile.mkdtemp(prefix="_ts_run_", dir=str(output_dir)))
        run_ml_output = run_tmp_dir / "segmentation_multilabel.nii.gz"
        try:
            totalsegmentator(
                input=str(input_path),
                output=str(run_ml_output),
                ml=True,
                fast=fast,
                fastest=fastest,
                task=effective_task,
                device=device,
                roi_subset=ts_roi_subset,
                statistics=False,
                quiet=False,
            )
            if not run_ml_output.is_file() or run_ml_output.stat().st_size < 100:
                raise RuntimeError(
                    f"TotalSegmentator ({effective_task}) 推理完成但未生成有效掩膜文件。"
                )
            shutil.move(str(run_ml_output), str(ml_output))
        finally:
            shutil.rmtree(run_tmp_dir, ignore_errors=True)

        label_map = self.get_label_map("total" if effective_task == "total_v3" else effective_task)
        if progress_cb:
            progress_cb(90, "分割推理完成，正在汇总掩膜文件...")

        return InferenceResult(
            engine=self.engine_id,
            task=effective_task,
            input_path=str(input_path),
            output_dir=str(output_dir),
            primary_mask_path=str(ml_output),
            mask_files=[str(ml_output)],
            label_map=label_map,
            metadata={
                "fast": fast,
                "fastest": fastest,
                "device": device,
                "roi_subset_requested": roi_subset_raw,
                "roi_subset_applied": ts_roi_subset,
                "roi_subset": roi_subset_raw,
                "effective_task": effective_task,
                "fallback_from": fallback_from,
            },
        )
