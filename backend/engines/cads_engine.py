from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import requests

from .base import (
    BaseSegEngine,
    InferenceResult,
    ProgressCallback,
    safe_extract_zip,
    verify_file_sha256,
)


def _resample_label_to_reference(src_path: Path, ref_img: nib.Nifti1Image) -> np.ndarray:
    """Load src mask and nearest-neighbor resample into ref_img grid if shape/affine differs."""
    src_img = nib.load(str(src_path))
    ref_shape = ref_img.shape[:3]
    if src_img.shape[:3] == ref_shape and np.allclose(src_img.affine, ref_img.affine, atol=1e-2):
        return np.rint(src_img.get_fdata()).astype(np.uint16)

    import SimpleITK as sitk

    # Save reference temporarily or construct via sitk if file exists
    src_sitk = sitk.ReadImage(str(src_path))
    ref_sitk = sitk.Image(int(ref_shape[0]), int(ref_shape[1]), int(ref_shape[2]), sitk.sitkUInt16)
    zooms = tuple(float(z) for z in ref_img.header.get_zooms()[:3])
    ref_sitk.SetSpacing(zooms)
    # Match via affine origin & direction (RAS -> LPS conversion)
    ras_to_lps = np.diag([-1.0, -1.0, 1.0, 1.0])
    aff_lps = ras_to_lps @ ref_img.affine
    origin = aff_lps[:3, 3].tolist()
    dir_mat = aff_lps[:3, :3] / np.maximum(np.array(zooms)[None, :], 1e-6)
    ref_sitk.SetOrigin(origin)
    ref_sitk.SetDirection(dir_mat.flatten().tolist())

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ref_sitk)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    resampled = resampler.Execute(src_sitk)
    arr = sitk.GetArrayFromImage(resampled)  # (z, y, x)
    return np.transpose(arr, (2, 1, 0)).astype(np.uint16)


class CADSEngine(BaseSegEngine):
    """CADS (167 CT 解剖结构) 独立适配器：所有权重严格隔离在 SegTool/weights/cads。"""

    engine_id = "cads"
    subproject_name = "cads"
    display_name = "CADS Whole-Body CT (167 Structures)"

    def _inject_env(self) -> None:
        os.environ["CADS_WEIGHTS_PATH"] = str(self.weights_dir)
        os.environ["nnUNet_raw"] = str(self.weights_dir)
        os.environ["nnUNet_preprocessed"] = str(self.weights_dir)
        os.environ["nnUNet_results"] = str(self.weights_dir)

        if self.source_dir and self.source_dir.exists():
            src_str = str(self.source_dir)
            if src_str not in sys.path:
                sys.path.insert(0, src_str)

    def _load_cads_label_config(self) -> Dict[str, Any]:
        lm_path = self.get_subproject_dir() / "label_map.json"
        if not lm_path.exists():
            return {"global_labels": {}, "task_to_global": {}, "tasks": {}}
        with open(lm_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def is_available(self) -> Dict[str, Any]:
        self._inject_env()
        try:
            import cads  # noqa: F401
            from cads.utils.inference import predict  # noqa: F401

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

    def check_model_installed(self, model_entry: Dict[str, Any]) -> bool:
        if not self.weights_dir.exists():
            return False
        expected = model_entry.get("expected_folder")
        if expected:
            ep = self.weights_dir / expected
            if ep.is_dir() and any(ep.iterdir()):
                return True
        task_id = model_entry.get("task_id")
        if task_id is not None:
            for child in self.weights_dir.iterdir():
                if child.is_dir() and child.name.startswith(f"Dataset{task_id}_") and any(child.iterdir()):
                    return True
        return False

    def download_model(
        self,
        model_entry: Dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
        mirror_prefix: str = "",
        cancel_check: Optional[Any] = None,
    ) -> Path:
        self._inject_env()
        from download_utils import download_file_atomic

        url = model_entry.get("download_url")
        if not url:
            raise ValueError(f"CADS 模型 {model_entry.get('id')} 未配置 download_url")

        expected_folder = model_entry.get("expected_folder", f"Dataset{model_entry.get('task_id')}")
        tmp_zip = self.weights_dir / f".tmp_{expected_folder}_{os.getpid()}.zip"

        try:
            download_file_atomic(
                url,
                tmp_zip,
                mirror_prefix=mirror_prefix,
                sha256=model_entry.get("sha256"),
                progress_cb=progress_cb,
                cancel_check=cancel_check,
                pct_start=5,
                pct_end=86,
                timeout=180,
                label=expected_folder,
            )
            if progress_cb:
                progress_cb(90, f"下载完成，正在安全解压 {expected_folder} 到隔离权重目录...")
            safe_extract_zip(tmp_zip, self.weights_dir)
            if progress_cb:
                progress_cb(100, f"CADS {expected_folder} 权重安装完成，已支持离线推理")
            return self.weights_dir / expected_folder
        finally:
            if tmp_zip.exists():
                tmp_zip.unlink(missing_ok=True)

    def fuse_cads_masks(
        self,
        reference_image_path: Path,
        task_mask_paths: Dict[int, Path],
        out_fused_path: Path,
        priority_order: Optional[List[int]] = None,
    ) -> Tuple[Path, Dict[int, Dict[str, str]], Dict[str, str], List[str]]:
        """
        Fuse multiple CADS sub-task masks into a single unified uint16 NIfTI using
        (task_id, local_id) -> global_id from subprojects/cads/label_map.json.
        Also returns per-task sub_masks so overlap-free per-structure stats stay exact.
        """
        cfg = self._load_cads_label_config()
        global_labels_raw = cfg.get("global_labels") or {}
        task_to_global = cfg.get("task_to_global") or {}

        ref_img = nib.load(str(reference_image_path))
        fused = np.zeros(ref_img.shape[:3], dtype=np.uint16)
        warnings: List[str] = []
        sub_masks_out: Dict[str, str] = {}

        # Lower-priority tasks written first so higher-priority tasks win overlap for display
        # Default priority: specialized fine structures (558, 557, 555, 552, 553, 551, 554, 556, 559)
        if priority_order is None:
            order = sorted(task_mask_paths.keys(), key=lambda t: {559: 0, 556: 1, 554: 2, 551: 3, 553: 4, 552: 5, 555: 6, 557: 7, 558: 8}.get(t, 5))
        else:
            order = [t for t in priority_order if t in task_mask_paths]

        overlap_voxels_total = 0
        for tid in order:
            mpath = Path(task_mask_paths[tid])
            if not mpath.exists():
                warnings.append(f"CADS Task {tid} 掩膜文件缺失: {mpath.name}")
                continue
            arr = _resample_label_to_reference(mpath, ref_img)
            mapping = task_to_global.get(str(tid)) or {}
            sub_masks_out[str(tid)] = str(mpath)

            unique_local = [int(v) for v in np.unique(arr) if int(v) > 0]
            if not unique_local:
                continue

            mapped = np.zeros_like(arr, dtype=np.uint16)
            for lid in unique_local:
                gid = int(mapping.get(str(lid), 0))
                if gid == 0:
                    warnings.append(f"CADS Task {tid} 标签 {lid} 未在 global_labels 中找到映射")
                    continue
                mapped[arr == lid] = np.uint16(gid)

            fg = mapped > 0
            overlap_voxels_total += int(np.count_nonzero(fg & (fused > 0)))
            fused[fg] = mapped[fg]

        if overlap_voxels_total > 0:
            warnings.append(
                f"多任务融合检测到 {overlap_voxels_total} 个重叠体素，展示掩膜按精细解剖优先级融合，逐结构统计保留各子任务原始掩膜。"
            )

        out_fused_path = Path(out_fused_path).resolve()
        out_fused_path.parent.mkdir(parents=True, exist_ok=True)
        fused_nii = nib.Nifti1Image(fused, ref_img.affine, ref_img.header.copy())
        fused_nii.set_data_dtype(np.uint16)
        nib.save(fused_nii, str(out_fused_path))

        global_label_map = {int(k): v for k, v in global_labels_raw.items()}
        return out_fused_path, global_label_map, sub_masks_out, warnings

    def run_inference(
        self,
        input_path: Path,
        output_dir: Path,
        task: str = "551",
        params: Optional[Dict[str, Any]] = None,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> InferenceResult:
        self._inject_env()
        params = params or {}
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        raw_tasks = params.get("tasks")
        if raw_tasks:
            task_ids: List[int] = [int(t) for t in raw_tasks]
        elif str(task).lower() == "all":
            task_ids = [551, 552, 553, 554, 555, 556, 557, 558, 559]
        else:
            task_ids = [int(task)]

        use_cpu = str(params.get("device", "gpu")).lower() == "cpu"
        preprocessing = bool(params.get("preprocessing", True))
        postprocessing = bool(params.get("postprocessing", True))

        if progress_cb:
            progress_cb(10, f"初始化 CADS 引擎，待执行子任务: {task_ids}...")

        from cads.utils.inference import predict

        task_mask_paths: Dict[int, Path] = {}
        for idx, tid in enumerate(task_ids, start=1):
            found_dir = None
            for child in self.weights_dir.iterdir():
                if child.is_dir() and child.name.startswith(f"Dataset{tid}_"):
                    found_dir = child
                    break
            if not found_dir:
                raise FileNotFoundError(
                    f"未在 {self.weights_dir} 找到 CADS Task {tid} 权重，请先在「模型中心」一键下载或离线导入。"
                )

            task_out_dir = output_dir / f"cads_task_{tid}"
            task_out_dir.mkdir(parents=True, exist_ok=True)

            if progress_cb:
                pct = int(15 + 70 * (idx - 1) / len(task_ids))
                progress_cb(pct, f"正在运行 CADS Task {tid} ({idx}/{len(task_ids)})...")

            predict(
                files_in=[str(input_path)],
                folder_out=str(task_out_dir),
                model_folder=str(self.weights_dir),
                task_id=tid,
                folds="all",
                use_cpu=use_cpu,
                preprocessing=preprocessing,
                postprocessing=postprocessing,
                nr_threads_preprocess=int(params.get("nr_threads_preprocess", 4)),
                nr_threads_saving=int(params.get("nr_threads_saving", 4)),
                verbose=False,
            )

            found_masks = sorted(task_out_dir.rglob("*.nii.gz"))
            if found_masks:
                task_mask_paths[tid] = found_masks[0]

        if not task_mask_paths:
            raise RuntimeError("CADS 推理结束，但未生成任何输出掩膜 (.nii.gz)。")

        if progress_cb:
            progress_cb(88, "正在融合 CADS 多任务掩膜为统一 uint16 全局解剖标签图...")

        fused_path, label_map, sub_masks, warnings = self.fuse_cads_masks(
            reference_image_path=input_path,
            task_mask_paths=task_mask_paths,
            out_fused_path=output_dir / "cads_fused_multilabel.nii.gz",
        )
        mask_files = [str(fused_path)] + [str(p) for p in task_mask_paths.values()]

        if progress_cb:
            progress_cb(92, f"CADS 融合完成（共 {len(task_mask_paths)} 个子任务）")

        return InferenceResult(
            engine=self.engine_id,
            task=",".join(map(str, task_ids)),
            input_path=str(input_path),
            output_dir=str(output_dir),
            primary_mask_path=str(fused_path),
            mask_files=mask_files,
            sub_masks=sub_masks,
            label_map=label_map,
            warnings=warnings,
            metadata={"task_ids": task_ids, "use_cpu": use_cpu},
        )
