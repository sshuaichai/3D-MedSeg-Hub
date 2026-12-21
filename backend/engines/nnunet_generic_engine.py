from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from .base import BaseSegEngine, InferenceResult, ProgressCallback


_SAFETENSORS_DTYPE_MAP = {
    "BOOL": ("?", False),
    "U8": ("u1", False),
    "I8": ("i1", False),
    "I16": ("<i2", False),
    "U16": ("<u2", False),
    "I32": ("<i4", False),
    "U32": ("<u4", False),
    "I64": ("<i8", False),
    "U64": ("<u8", False),
    "F16": ("<f2", True),
    "F32": ("<f4", True),
    "F64": ("<f8", True),
    "BF16": ("<u2", True),
}

_LABEL_ZH_OVERRIDES = {
    "nodule": "肺结节 (LIDC-IDRI)",
    "lung_nodule": "肺结节",
    "lung_nodules": "肺结节",
    "cancer": "肺肿瘤/大结节 (MSD-Lung)",
    "non-small cell lung cancer": "非小细胞肺癌病灶 (NSCLC)",
    "non_small_cell_lung_cancer": "非小细胞肺癌病灶 (NSCLC)",
}


def _ensure_pth_from_safetensors(
    fold_dir: Path,
    fallback_trainer: str = "nnUNetTrainer",
    fallback_config: str = "3d_fullres",
) -> Optional[Path]:
    """
    Convert a MIC-DKFZ nnU-Net v2 Hugging Face Hub `checkpoint_final.safetensors`
    into a standard `checkpoint_final.pth` compatible with local `nnunetv2` predictors.
    Zero dependency on optional `safetensors` package; upcasts fp16/bf16 weights to fp32.
    """
    pth_path = fold_dir / "checkpoint_final.pth"
    if pth_path.is_file() and pth_path.stat().st_size > 1024:
        return pth_path
    st_path = fold_dir / "checkpoint_final.safetensors"
    if not st_path.is_file() or st_path.stat().st_size < 1024:
        return None

    import math
    import uuid
    import numpy as np
    import torch

    file_size = st_path.stat().st_size
    if file_size < 16:
        raise ValueError(f"safetensors 权重文件过小或已损坏: {st_path}")

    with open(st_path, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        if hdr_len == 0 or hdr_len > 32 * 1024 * 1024 or (8 + hdr_len) > file_size:
            raise ValueError(f"safetensors 头部长度非法 ({hdr_len} bytes): {st_path}")
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"safetensors 头部格式非法: {st_path}")
        data_start = 8 + hdr_len
        data_len = file_size - data_start
        meta = header.get("__metadata__") or {}

        def _parse_meta(key: str, default: Any) -> Any:
            raw = meta.get(key)
            if raw is None:
                return default
            try:
                return json.loads(raw)
            except Exception:
                return raw

        trainer_name = str(_parse_meta("trainer_name", fallback_trainer) or fallback_trainer)
        config_name = str(_parse_meta("configuration", fallback_config) or fallback_config)
        mirror_axes_raw = _parse_meta("inference_allowed_mirroring_axes", [0, 1, 2])
        mirror_axes = tuple(int(a) for a in mirror_axes_raw) if isinstance(mirror_axes_raw, (list, tuple)) else None

        state_dict: Dict[str, Any] = {}
        for tname, tinfo in header.items():
            if tname in ("__metadata__", "__nnunet_checkpoint_state__"):
                continue
            if not isinstance(tinfo, dict):
                raise ValueError(f"safetensors 张量元数据格式非法: {tname}")
            dtype_str = str(tinfo.get("dtype", "")).upper()
            if dtype_str not in _SAFETENSORS_DTYPE_MAP:
                raise ValueError(f"safetensors 包含不支持的数据类型 {dtype_str!r} (tensor={tname})")
            shape_raw = tinfo.get("shape")
            if not isinstance(shape_raw, list) or any(
                not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape_raw
            ):
                raise ValueError(f"safetensors 张量维度非法 (tensor={tname}): {shape_raw}")
            shape = tuple(int(d) for d in shape_raw)
            offsets = tinfo.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(not isinstance(o, int) or isinstance(o, bool) for o in offsets)
            ):
                raise ValueError(f"safetensors 缺少有效整数 data_offsets (tensor={tname})")
            off_start, off_end = offsets[0], offsets[1]
            if off_start < 0 or off_end < off_start or off_end > data_len:
                raise ValueError(f"safetensors 张量偏移越界 [{off_start}, {off_end}] / {data_len} (tensor={tname})")
            np_dt, is_float = _SAFETENSORS_DTYPE_MAP[dtype_str]
            itemsize = np.dtype(np_dt).itemsize
            expected_nbytes = math.prod(shape) * itemsize
            if (off_end - off_start) != expected_nbytes:
                raise ValueError(
                    f"safetensors 张量字节长度不匹配 (tensor={tname}: got {off_end - off_start}, expected {expected_nbytes})"
                )
            fh.seek(data_start + off_start)
            raw_bytes = fh.read(expected_nbytes)
            if len(raw_bytes) != expected_nbytes:
                raise ValueError(f"safetensors 截断读取失败 (tensor={tname})")
            if dtype_str == "BF16":
                u16 = np.frombuffer(raw_bytes, dtype="<u2").copy()
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32).reshape(shape)
                tensor = torch.from_numpy(arr.copy())
            else:
                arr = np.frombuffer(raw_bytes, dtype=np_dt).reshape(shape).copy()
                tensor = torch.from_numpy(arr)
                if is_float and tensor.dtype == torch.float16:
                    tensor = tensor.float()
            state_dict[tname] = tensor

    # Reconstruct PyTorch shared-module aliases deduplicated by safetensors in nnU-Net v2.8+:
    # 1) ConvDropoutNormReLU aliases `.conv.` -> `.all_modules.0.` and `.norm.` -> `.all_modules.1.`
    # 2) UNetDecoder aliases `encoder.*` -> `decoder.encoder.*`
    for k, v in list(state_dict.items()):
        if ".conv." in k:
            alias_k = k.replace(".conv.", ".all_modules.0.")
            state_dict.setdefault(alias_k, v)
        elif ".norm." in k:
            alias_k = k.replace(".norm.", ".all_modules.1.")
            state_dict.setdefault(alias_k, v)
    for k, v in list(state_dict.items()):
        if k.startswith("encoder."):
            state_dict.setdefault("decoder." + k, v)

    ckpt_obj = {
        "network_weights": state_dict,
        "trainer_name": trainer_name,
        "init_args": {"configuration": config_name},
        "inference_allowed_mirroring_axes": mirror_axes,
        "current_epoch": int(_parse_meta("current_epoch", 1000) or 1000),
    }
    tmp_pth = fold_dir / f".tmp_ckpt_{os.getpid()}_{uuid.uuid4().hex[:8]}.pth"
    try:
        torch.save(ckpt_obj, str(tmp_pth))
        os.replace(str(tmp_pth), str(pth_path))
    finally:
        if tmp_pth.exists():
            tmp_pth.unlink(missing_ok=True)
    return pth_path


class GenericNNUNetEngine(BaseSegEngine):
    """通用 nnU-Net v2 插件引擎：支持随时接入任意第三方公开权重或课题组自训权重。"""

    engine_id = "custom_nnunet"
    subproject_name = "nnunet_v2"
    display_name = "Custom / Community nnU-Net v2"

    def _inject_env(self) -> None:
        os.environ["nnUNet_raw"] = str(self.weights_dir)
        os.environ["nnUNet_preprocessed"] = str(self.weights_dir)
        os.environ["nnUNet_results"] = str(self.weights_dir)
        ext_dir = str((Path(__file__).resolve().parent / "nnunet_ext_trainers").resolve())
        cur_ext = os.environ.get("nnUNet_extTrainer", "").strip()
        parts = [p for p in cur_ext.split(os.pathsep) if p.strip()]
        if ext_dir not in parts:
            parts.append(ext_dir)
            os.environ["nnUNet_extTrainer"] = os.pathsep.join(parts)

    def is_available(self) -> Dict[str, Any]:
        self._inject_env()
        try:
            import nnunetv2  # noqa: F401

            return {
                "available": True,
                "engine": self.engine_id,
                "weights_dir": str(self.weights_dir),
            }
        except Exception as exc:
            return {
                "available": False,
                "engine": self.engine_id,
                "weights_dir": str(self.weights_dir),
                "error": str(exc),
            }

    def _find_dataset_dir(self, expected_or_task: str) -> Optional[Path]:
        if not self.weights_dir.exists():
            return None
        direct = self.weights_dir / str(expected_or_task)
        if direct.is_dir():
            return direct
        for child in self.weights_dir.iterdir():
            if child.is_dir() and (
                child.name.startswith(f"Dataset{expected_or_task}_")
                or child.name == f"Dataset{expected_or_task}"
                or child.name.startswith(f"Dataset{int(expected_or_task):03d}_")
                if str(expected_or_task).isdigit()
                else False
            ):
                return child
        return None

    def check_model_installed(self, model_entry: Dict[str, Any]) -> bool:
        target = model_entry.get("expected_folder") or model_entry.get("task_id") or model_entry.get("task")
        if not target:
            return False
        # Support standalone checkpoint weights stored under <data_root>/weights/<local_subdir>/<expected_folder>
        local_sub = model_entry.get("local_subdir")
        if local_sub:
            weights_base = self.weights_dir.parent
            alt_dir = weights_base / str(local_sub) / str(target)
            if alt_dir.is_dir() and (
                any(alt_dir.glob("*.pth")) or any(alt_dir.glob("*.pt")) or any(alt_dir.glob("*.onnx"))
            ):
                return True
        ds_dir = self._find_dataset_dir(str(target))
        if not ds_dir:
            return False
        # Require actual checkpoint (.pth or HF .safetensors) and trainer plans inside the dataset folder
        has_ckpt = (
            any(ds_dir.rglob("*.pth"))
            or any(ds_dir.rglob("checkpoint_*.pth"))
            or any(ds_dir.rglob("checkpoint_*.safetensors"))
        )
        has_plans = any(ds_dir.rglob("plans.json")) or any(ds_dir.rglob("dataset.json"))
        return bool(has_ckpt and has_plans)

    def _load_dataset_label_map(self, task: str) -> Dict[int, Dict[str, str]]:
        ds_dir = self._find_dataset_dir(str(task))
        if ds_dir:
            for dj in ds_dir.rglob("dataset.json"):
                try:
                    data = json.loads(dj.read_text(encoding="utf-8"))
                    labels = data.get("labels") or {}
                    out: Dict[int, Dict[str, str]] = {}
                    for name, idx in labels.items():
                        if str(name).strip().lower() == "ignore":
                            continue
                        if isinstance(idx, int) and idx > 0:
                            zh = _LABEL_ZH_OVERRIDES.get(str(name).strip().lower(), name)
                            slug_k = str(name).strip().lower().replace(" ", "_").replace("-", "_")
                            out[idx] = {"key": slug_k, "en": name, "zh": zh}
                        elif isinstance(idx, list):
                            continue
                    if out:
                        return out
                except Exception:
                    continue
        return self.get_label_map("template")

    def download_model(
        self,
        model_entry: Dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
        mirror_prefix: str = "",
        cancel_check: Optional[Any] = None,
    ) -> Path:
        hf_repo = str(model_entry.get("hf_nnunet_repo") or "").strip()
        hf_sub = str(model_entry.get("hf_nnunet_subpath") or "").strip().strip("/")
        if hf_repo and hf_sub:
            from download_utils import download_file_atomic

            files = [
                f"{hf_sub}/dataset.json",
                f"{hf_sub}/plans.json",
                f"{hf_sub}/crossval_results_folds_0_1_2_3_4/summary.json",
                f"{hf_sub}/fold_0/checkpoint_final.safetensors",
            ]
            total_n = len(files)
            for idx, rel in enumerate(files, start=1):
                dst = self.weights_dir / rel
                p0 = int(5 + 90 * (idx - 1) / total_n)
                p1 = int(5 + 90 * idx / total_n)
                download_file_atomic(
                    f"https://huggingface.co/{hf_repo}/resolve/main/{rel}",
                    dst,
                    mirror_prefix=mirror_prefix,
                    progress_cb=progress_cb,
                    cancel_check=cancel_check,
                    pct_start=p0,
                    pct_end=max(p0 + 1, p1),
                    timeout=300,
                    label=f"{hf_repo}/{Path(rel).name}",
                )
            if progress_cb:
                progress_cb(100, f"MIC-DKFZ nnU-Net 权重 {hf_repo} 下载完成")
            return self.weights_dir / hf_sub
        raise NotImplementedError("通用 nnU-Net 模型请通过 WeightManager 在线拉取或离线导入 .segpkg/.zip 权重包。")

    def run_inference(
        self,
        input_path: Path,
        output_dir: Path,
        task: str,
        params: Optional[Dict[str, Any]] = None,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> InferenceResult:
        self._inject_env()
        params = params or {}
        input_path = Path(input_path).resolve()
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        configuration = str(params.get("configuration") or "").strip()
        trainer_name = str(params.get("trainer") or "").strip()
        plans_name = str(params.get("plans") or "").strip()
        raw_folds = params.get("folds")
        folds: Optional[list[str]] = None
        if raw_folds is not None:
            if isinstance(raw_folds, (list, tuple)):
                folds = [str(f).strip() for f in raw_folds if str(f).strip() != ""]
            else:
                fs = str(raw_folds).strip()
                if fs != "":
                    folds = [fs]
        # Auto-detect matching (trainer, plans, configuration) tuple & folds from local Dataset* folder!
        ds_dir = self._find_dataset_dir(str(task))
        if ds_dir is None and not str(task).isdigit():
            raise RuntimeError(
                f"权重「{task}」为独立开源权重文件（SAM/MedSAM2/YOLOv8/专用 ONNX，已拉取至本地 weights/ 目录供模型库与二次开发使用），"
                "非标准 nnU-Net v2 目录格式，暂不支持工作台一键自动推理。"
                "超声一键自动分割请选用已原生适配的 ONNX/nnU-Net 模型（BUSI 乳腺 ONNX、CAMUS 心脏 ONNX、EchoNet 左室 ONNX、LaborView 产科 ONNX 或 CAMUS EchoGAINS nnU-Net）。"
            )
        if ds_dir is not None:
            trainer_dirs = [p for p in sorted(ds_dir.iterdir()) if p.is_dir() and "__" in p.name]
            matched_dirs = []
            for td in trainer_dirs:
                parts = td.name.split("__")
                if len(parts) < 3:
                    continue
                td_tr, td_pl, td_cfg = parts[0], parts[1], parts[-1]
                if trainer_name and td_tr != trainer_name:
                    continue
                if plans_name and td_pl != plans_name:
                    continue
                if configuration and td_cfg != configuration:
                    continue
                matched_dirs.append((td, td_tr, td_pl, td_cfg))
            if matched_dirs:
                chosen_td, td_tr, td_pl, td_cfg = matched_dirs[0]
                if not trainer_name:
                    trainer_name = td_tr
                if not plans_name:
                    plans_name = td_pl
                if not configuration:
                    configuration = td_cfg
                if folds is None:
                    found_folds = sorted(
                        p.name.replace("fold_", "")
                        for p in chosen_td.iterdir()
                        if p.is_dir()
                        and p.name.startswith("fold_")
                        and (
                            (p / "checkpoint_final.pth").is_file()
                            or (p / "checkpoint_best.pth").is_file()
                            or (p / "checkpoint_final.safetensors").is_file()
                        )
                    )
                    if found_folds:
                        folds = found_folds
                # Convert any Hugging Face nnUNet v2 `.safetensors` checkpoint to `.pth` on first run!
                for f_id in (folds or ["0"]):
                    f_dir = chosen_td / f"fold_{f_id}"
                    if f_dir.is_dir() and not (f_dir / "checkpoint_final.pth").is_file() and (f_dir / "checkpoint_final.safetensors").is_file():
                        if progress_cb:
                            progress_cb(12, f"首次加载：正在将 fold_{f_id} safetensors 权重转换为本地 nnU-Net 格式...")
                        _ensure_pth_from_safetensors(f_dir, fallback_trainer=trainer_name, fallback_config=configuration)
        if not configuration:
            configuration = "3d_fullres"
        device = "cpu" if str(params.get("device", "gpu")).lower() == "cpu" else "cuda"

        # Isolated staging: ONLY copy the single input case as case_0000.nii.gz
        import tempfile
        import nibabel as nib

        stage_in = Path(tempfile.mkdtemp(prefix="_nnunet_in_", dir=str(output_dir)))
        stage_out = Path(tempfile.mkdtemp(prefix="_nnunet_out_", dir=str(output_dir)))

        try:
            suffix = ".nii.gz" if input_path.name.lower().endswith(".nii.gz") else input_path.suffix
            staged_file = stage_in / f"case_0000{suffix}"
            shutil.copy2(input_path, staged_file)

            if progress_cb:
                progress_cb(15, f"启动通用 nnU-Net v2 推理 (Dataset {task}, {configuration}, {device})...")

            cli_wrapper = Path(__file__).resolve().parent / "_nnunet_cli_entry.py"
            cmd = [
                sys.executable,
                str(cli_wrapper),
                "-i",
                str(stage_in),
                "-o",
                str(stage_out),
                "-d",
                str(task),
                "-c",
                configuration,
                "-device",
                device,
                "-npp",
                "1",
                "-nps",
                "1",
                "--disable_progress_bar",
            ]
            if bool(params.get("fast", False)):
                cmd.append("--disable_tta")
            if trainer_name and trainer_name != "nnUNetTrainer":
                cmd.extend(["-tr", trainer_name])
            if plans_name and plans_name != "nnUNetPlans":
                cmd.extend(["-p", plans_name])
            if folds:
                cmd.extend(["-f"] + folds)

            # Redirect output to a temp log file instead of PIPE to prevent OS pipe-buffer deadlocks on Windows
            log_path = stage_out / "_nnunet_cli.log"
            with open(log_path, "w", encoding="utf-8", errors="replace") as log_fh:
                proc = subprocess.run(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=os.environ.copy())
            if getattr(proc, "returncode", 0) != 0:
                try:
                    err_tail = log_path.read_text(encoding="utf-8", errors="replace").strip()[-1200:]
                except Exception:
                    err_tail = ""
                raise RuntimeError(
                    f"nnU-Net v2 推理失败 (Dataset {task}, exit={proc.returncode}): {err_tail}"
                )

            found = sorted(stage_out.glob("*.nii.gz")) + sorted(stage_out.glob("*.nii"))
            if not found:
                raise RuntimeError(f"nnU-Net v2 推理完成但未在输出目录生成掩膜 (Dataset {task})")

            final_mask = output_dir / "segmentation_multilabel.nii.gz"
            if final_mask.exists():
                final_mask.unlink(missing_ok=True)
            src_pred = found[0]
            if src_pred.name.lower().endswith(".nii.gz"):
                shutil.move(str(src_pred), str(final_mask))
            else:
                # Properly gzip-encode uncompressed .nii outputs instead of mislabeling raw bytes as .nii.gz!
                pred_nii = nib.load(str(src_pred))
                nib.save(pred_nii, str(final_mask))
        finally:
            shutil.rmtree(stage_in, ignore_errors=True)
            shutil.rmtree(stage_out, ignore_errors=True)

        label_map = self._load_dataset_label_map(str(task))
        if progress_cb:
            progress_cb(90, "通用 nnU-Net v2 推理完成")

        return InferenceResult(
            engine=self.engine_id,
            task=str(task),
            input_path=str(input_path),
            output_dir=str(output_dir),
            primary_mask_path=str(final_mask),
            mask_files=[str(final_mask)],
            label_map=label_map,
            metadata={"configuration": configuration, "device": device},
        )
