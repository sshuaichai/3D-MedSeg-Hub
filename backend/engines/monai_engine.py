from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from .base import (
    BaseSegEngine,
    InferenceResult,
    ProgressCallback,
    safe_extract_zip,
    verify_file_sha256,
)


def _validate_and_cast_integer_mask(arr: Any, task: str) -> Any:
    """Validate finiteness, strict integrality (rtol=0), and [0, 65535] bounds before integer casting."""
    import numpy as np

    arr_f = np.asarray(arr, dtype=np.float64)
    if arr_f.ndim == 4 and arr_f.shape[-1] == 1:
        arr_f = arr_f[..., 0]
    elif arr_f.ndim == 4 and arr_f.shape[0] == 1:
        arr_f = arr_f[0]
    if arr_f.size == 0 or not np.isfinite(arr_f).all():
        raise RuntimeError(f"MONAI Bundle ({task}) 输出掩膜包含 NaN/Inf 或为空数组")
    rounded = np.rint(arr_f)
    if not np.allclose(arr_f, rounded, rtol=0.0, atol=1e-3):
        max_dev = float(np.max(np.abs(arr_f - rounded)))
        raise RuntimeError(f"MONAI Bundle ({task}) 输出非离散整数标签图（最大偏差 {max_dev:.4f}）")
    r_min = float(rounded.min())
    r_max = float(rounded.max())
    if r_min < 0.0 or r_max > 65535.0:
        raise RuntimeError(f"MONAI Bundle ({task}) 输出标签值越界 [{r_min:.0f}, {r_max:.0f}]")
    out_dtype = np.uint16 if int(r_max) > 255 else np.uint8
    return rounded.astype(out_dtype)


class MONAIEngine(BaseSegEngine):
    """MONAI Model Zoo / Bundle & VISTA3D 独立适配器：权重隔离在 SegTool/weights/monai。"""

    engine_id = "monai"
    subproject_name = "monai"
    display_name = "MONAI Model Zoo & VISTA3D"

    def _inject_env(self) -> None:
        os.environ["MONAI_DATA_DIRECTORY"] = str(self.weights_dir)
        if self.source_dir and self.source_dir.exists():
            src_str = str(self.source_dir)
            if src_str not in sys.path:
                sys.path.insert(0, src_str)

    def is_available(self) -> Dict[str, Any]:
        self._inject_env()
        try:
            import monai  # noqa: F401
            from monai.bundle import ConfigWorkflow  # noqa: F401

            return {
                "available": True,
                "engine": self.engine_id,
                "monai_version": getattr(monai, "__version__", "unknown"),
                "weights_dir": str(self.weights_dir),
            }
        except Exception as exc:
            return {
                "available": False,
                "engine": self.engine_id,
                "weights_dir": str(self.weights_dir),
                "error": str(exc),
            }

    def _bundle_has_weights(self, bundle_dir: Path) -> bool:
        if not bundle_dir.is_dir():
            return False
        has_config = (bundle_dir / "configs").is_dir() or any(bundle_dir.glob("*.json")) or any(bundle_dir.glob("*.yaml"))
        has_weights = any(bundle_dir.rglob("*.pt")) or any(bundle_dir.rglob("*.pth")) or any(bundle_dir.rglob("*.ts"))
        return bool(has_config and has_weights)

    def check_model_installed(self, model_entry: Dict[str, Any]) -> bool:
        expected = model_entry.get("expected_folder") or model_entry.get("task")
        if not expected:
            return False
        return self._bundle_has_weights(self.weights_dir / str(expected))

    def download_model(
        self,
        model_entry: Dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
        mirror_prefix: str = "",
        cancel_check: Optional[Any] = None,
    ) -> Path:
        self._inject_env()
        from download_utils import download_file_atomic

        bundle_name = str(model_entry.get("expected_folder") or model_entry.get("task"))
        hf_repo = str(model_entry.get("hf_bundle_repo") or "").strip()
        url = model_entry.get("download_url")

        if hf_repo:
            bundle_dir = self.weights_dir / bundle_name
            bundle_dir.mkdir(parents=True, exist_ok=True)
            if progress_cb:
                progress_cb(4, f"正在连接 HuggingFace 获取 MONAI Bundle ({hf_repo}) 文件清单...")
            files = []
            for api_u in (
                f"https://huggingface.co/api/models/{hf_repo}/tree/main?recursive=true",
                f"https://hf-mirror.com/api/models/{hf_repo}/tree/main?recursive=true",
            ):
                try:
                    r = requests.get(api_u, timeout=25, headers={"User-Agent": "3D-MedSeg-Hub/3.0"})
                    r.raise_for_status()
                    files = [x for x in r.json() if x.get("type") == "file"]
                    break
                except Exception:
                    continue
            keep_prefixes = ("configs/", "models/", "scripts/", "LICENSE")
            to_dl = [
                f for f in files
                if any(f["path"].startswith(p) for p in keep_prefixes)
                and not f["path"].endswith((".md", ".png", ".jpg"))
            ]
            if not to_dl:
                raise RuntimeError(f"无法获取 MONAI Bundle {hf_repo} 的文件清单")
            total_n = len(to_dl)
            for idx, item in enumerate(to_dl, start=1):
                rel = item["path"]
                dst = bundle_dir / rel
                p0 = int(6 + 90 * (idx - 1) / total_n)
                p1 = int(6 + 90 * idx / total_n)
                download_file_atomic(
                    f"https://huggingface.co/{hf_repo}/resolve/main/{rel}",
                    dst,
                    mirror_prefix=mirror_prefix,
                    progress_cb=progress_cb,
                    cancel_check=cancel_check,
                    pct_start=p0,
                    pct_end=max(p0 + 1, p1),
                    timeout=240,
                    label=f"{bundle_name}/{rel}",
                )
            if progress_cb:
                progress_cb(100, f"MONAI Bundle {bundle_name} 安装完成")
            return bundle_dir

        if url and str(url).split("?")[0].lower().endswith(".zip"):
            tmp_zip = self.weights_dir / f".tmp_{bundle_name}_{os.getpid()}.zip"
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
                    label=bundle_name,
                )
                if progress_cb:
                    progress_cb(90, f"正在安全解压 MONAI Bundle: {bundle_name}...")
                safe_extract_zip(tmp_zip, self.weights_dir)
                if progress_cb:
                    progress_cb(100, f"MONAI Bundle {bundle_name} 安装完成")
                return self.weights_dir / bundle_name
            finally:
                if tmp_zip.exists():
                    tmp_zip.unlink(missing_ok=True)

        # Fallback: monai.bundle.download
        if progress_cb:
            progress_cb(15, f"通过 MONAI Bundle API 下载: {bundle_name}...")
        from monai.bundle import download

        download(name=bundle_name, bundle_dir=str(self.weights_dir))
        if progress_cb:
            progress_cb(100, f"MONAI Bundle {bundle_name} 安装完成")
        return self.weights_dir / bundle_name

    def run_inference(
        self,
        input_path: Path,
        output_dir: Path,
        task: str = "wholeBody_ct_segmentation",
        params: Optional[Dict[str, Any]] = None,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> InferenceResult:
        self._inject_env()
        params = params or {}
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        bundle_dir = self.weights_dir / task
        if not self._bundle_has_weights(bundle_dir):
            raise FileNotFoundError(
                f"未在 {self.weights_dir} 找到完整的 MONAI Bundle ({task})，请先在「模型中心」下载或离线导入。"
            )

        if str(bundle_dir) not in sys.path:
            sys.path.insert(0, str(bundle_dir))
        if progress_cb:
            progress_cb(10, f"初始化 MONAI Bundle: {task}...")

        import inspect
        import json
        import nibabel as nib
        import numpy as np
        import torch
        from monai.bundle import ConfigWorkflow

        # MONAI >= 1.5 removed the deprecated `img_size` kwarg from SwinUNETR.__init__,
        # while official Hugging Face bundles (e.g. swin_unetr_btcv_segmentation v0.5.0)
        # still pass `img_size` in configs/inference.json. Apply an in-process compat shim.
        try:
            from monai.networks.nets import swin_unetr as _swin_mod

            _swin_cls = getattr(_swin_mod, "SwinUNETR", None)
            if _swin_cls is not None and not getattr(_swin_cls.__init__, "_medseg_img_size_compat", False):
                _sig = inspect.signature(_swin_cls.__init__)
                if "img_size" not in _sig.parameters:
                    _orig_init = _swin_cls.__init__

                    def _compat_swin_init(self_obj, *args, **kwargs):
                        kwargs.pop("img_size", None)
                        return _orig_init(self_obj, *args, **kwargs)

                    _compat_swin_init._medseg_img_size_compat = True  # type: ignore[attr-defined]
                    _swin_cls.__init__ = _compat_swin_init
        except Exception:
            pass

        import tempfile

        use_cpu = str(params.get("device", "gpu")).lower() == "cpu" or not torch.cuda.is_available()
        device_str = "cpu" if use_cpu else "cuda:0"
        device_obj = torch.device(device_str)

        # Fresh per-run isolated input & prediction directories (created inside try so setup errors never leak)
        stage_dir: Optional[Path] = None
        pred_dir: Optional[Path] = None
        primary_mask = output_dir / "segmentation_multilabel.nii.gz"
        if primary_mask.exists():
            primary_mask.unlink(missing_ok=True)
        workflow = None
        initialized = False
        try:
            stage_dir = Path(tempfile.mkdtemp(prefix="_monai_in_", dir=str(output_dir)))
            pred_dir = Path(tempfile.mkdtemp(prefix="_monai_out_", dir=str(output_dir)))
            staged_input = stage_dir / input_path.name
            shutil.copy2(input_path, staged_input)
            cfg_file = bundle_dir / "configs" / "inference.json"
            if not cfg_file.exists():
                cfg_file = bundle_dir / "configs" / "inference.yaml"
            if not cfg_file.exists():
                raise FileNotFoundError(f"MONAI Bundle 缺少 inference 配置文件: {bundle_dir / 'configs'}")

            # Parse full bundle config dict so heterogeneous MONAI bundles (dict vs string datalist,
            # SlidingWindowInferer vs SimpleInferer, run/evaluating/inference) all execute cleanly.
            cfg_obj: Dict[str, Any] = {}
            if cfg_file.suffix.lower() == ".json":
                try:
                    parsed = json.loads(cfg_file.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        cfg_obj = parsed
                except Exception:
                    cfg_obj = {}
            else:
                try:
                    import yaml

                    parsed_yaml = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
                    if isinstance(parsed_yaml, dict):
                        cfg_obj = parsed_yaml
                except Exception:
                    cfg_obj = {}
            cfg_keys = set(cfg_obj.keys())

            run_id = "run"
            for cand_run in ("run", "evaluating", "inference", "infer"):
                if cand_run in cfg_keys:
                    run_id = cand_run
                    break

            staged_posix = staged_input.as_posix()
            uses_dict_transforms = any(
                tok in json.dumps(cfg_obj, ensure_ascii=False)
                for tok in ("LoadImaged", "EnsureChannelFirstd", "load_decathlon_datalist", '"keys"')
            )

            def _format_datalist_value(existing_val: Any) -> Any:
                if isinstance(existing_val, list) and existing_val and isinstance(existing_val[0], dict):
                    sample = dict(existing_val[0])
                    if "image" in sample:
                        sample["image"] = staged_posix
                        return [sample]
                if uses_dict_transforms:
                    return [{"image": staged_posix}]
                return [staged_posix]

            override: Dict[str, Any] = {
                "bundle_root": bundle_dir.as_posix(),
                "output_dir": pred_dir.as_posix(),
                "device": device_obj,
            }
            if "dataset_dir" in cfg_keys or not cfg_keys:
                override["dataset_dir"] = stage_dir.as_posix()
            if "datalist" in cfg_keys or not cfg_keys:
                override["datalist"] = _format_datalist_value(cfg_obj.get("datalist"))
            if "test_datalist" in cfg_keys:
                override["test_datalist"] = _format_datalist_value(cfg_obj.get("test_datalist"))
            if "images" in cfg_keys:
                override["images"] = [staged_posix]
            if isinstance(cfg_obj.get("dataloader"), dict):
                override["dataloader#num_workers"] = 0
            inferer_cfg = cfg_obj.get("inferer")
            if isinstance(inferer_cfg, dict):
                target_s = str(inferer_cfg.get("_target_") or "")
                if "SlidingWindowInferer" in target_s or "sw_batch_size" in inferer_cfg:
                    override["inferer#sw_batch_size"] = 1
            evaluator_cfg = cfg_obj.get("evaluator")
            if isinstance(evaluator_cfg, dict) and not use_cpu:
                if "SupervisedEvaluator" in str(evaluator_cfg.get("_target_") or "") or "amp" in evaluator_cfg:
                    override["evaluator#amp"] = True

            if progress_cb:
                progress_cb(25, f"正在执行 MONAI {task} 推理 (device={device_str})...")

            workflow = ConfigWorkflow(
                workflow_type="infer",
                config_file=str(cfg_file),
                meta_file=str(bundle_dir / "configs" / "metadata.json")
                if (bundle_dir / "configs" / "metadata.json").exists()
                else None,
                run_id=run_id,
                **override,
            )
            workflow.initialize()
            initialized = True
            workflow.run()

            found_masks = sorted(str(p) for p in pred_dir.rglob("*.nii.gz")) + sorted(
                str(p) for p in pred_dir.rglob("*.nii")
            )
            if not found_masks:
                raise RuntimeError(
                    f"MONAI Bundle ({task}) 推理完成但未生成掩膜文件，请确认输入影像格式与模态匹配。"
                )

            # Validate and normalize argmax outputs (e.g. wholeBrainSeg UNesT float32) to compact integer label NIfTI
            src_nii = nib.load(found_masks[0])
            int_arr = _validate_and_cast_integer_mask(src_nii.dataobj, task)
            out_hdr = src_nii.header.copy()
            out_hdr.set_data_dtype(int_arr.dtype)
            nib.save(nib.Nifti1Image(int_arr, src_nii.affine, header=out_hdr), str(primary_mask))
        finally:
            if initialized and workflow is not None:
                try:
                    workflow.finalize()
                except Exception:
                    pass
            if stage_dir is not None:
                shutil.rmtree(stage_dir, ignore_errors=True)
            if pred_dir is not None:
                shutil.rmtree(pred_dir, ignore_errors=True)

        if not primary_mask.is_file():
            raise RuntimeError(f"MONAI Bundle ({task}) 未能写出最终掩膜文件")

        label_map = self.get_label_map(task)
        if progress_cb:
            progress_cb(92, f"MONAI Bundle {task} 推理完成")

        return InferenceResult(
            engine=self.engine_id,
            task=task,
            input_path=str(input_path),
            output_dir=str(output_dir),
            primary_mask_path=str(primary_mask),
            mask_files=[str(primary_mask)],
            label_map=label_map,
            metadata={"bundle": task, "device": device_str, "run_id": run_id},
        )
