from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import nibabel as nib
import numpy as np
from PIL import Image

from .base import BaseSegEngine, InferenceResult, ProgressCallback

US_TASK_SPECS: Dict[str, Dict[str, Any]] = {
    "us_camus": {
        "subdir": "augmented_camus",
        "filename": "model.onnx",
        "size": 256,
        "channels": 1,
        "mode": "multiclass_argmax",
        "labels": {
            1: {"key": "lv_cavity", "en": "LV Endocardium", "zh": "左心室腔"},
            2: {"key": "lv_myocardium", "en": "LV Myocardium", "zh": "左室心肌"},
        },
    },
    "us_echonet": {
        "subdir": "echonet_dynamic",
        "filename": "echonet-dynamic.onnx",
        "size": 112,
        "channels": 3,
        "norm": "imagenet",
        "mode": "binary_logit",
        "output_activation": "logit",
        "labels": {
            1: {"key": "lv_cavity", "en": "Left Ventricle", "zh": "左心室腔"},
        },
    },
    "us_busi_breast": {
        "subdir": "busi_breast_unet",
        "filename": "segmenter.onnx",
        "size": 256,
        "channels": 3,
        "norm": "imagenet",
        "mode": "binary_logit",
        "output_activation": "logit",
        "labels": {
            1: {"key": "breast_lesion", "en": "Breast Lesion", "zh": "乳腺病灶"},
        },
    },
    "us_laborview_obstetric": {
        "subdir": "laborview_obstetric",
        "filename": "laborview_mobilevit.onnx",
        "size": 256,
        "channels": 3,
        "norm": "unit",
        "mode": "multiclass_argmax",
        "labels": {
            1: {"key": "pubic_symphysis", "en": "Pubic Symphysis", "zh": "耻骨联合"},
            2: {"key": "fetal_head", "en": "Fetal Head", "zh": "胎头"},
        },
    },
}


class UltrasoundONNXEngine(BaseSegEngine):
    """Lightweight ONNX Runtime adapter for verified MIT-licensed public ultrasound models."""

    engine_id = "ultrasound_onnx"
    subproject_name = "ultrasound"
    display_name = "Ultrasound ONNX (MIT)"

    def is_available(self) -> Dict[str, Any]:
        try:
            import onnxruntime  # noqa: F401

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

    def _model_file(self, task: str) -> Optional[Path]:
        spec = US_TASK_SPECS.get(task)
        if not spec:
            return None
        p = self.weights_dir / spec["subdir"] / spec["filename"]
        return p if p.is_file() else None

    def check_model_installed(self, model_entry: Dict[str, Any]) -> bool:
        task = str(model_entry.get("task") or "")
        p = self._model_file(task)
        if p is not None and p.stat().st_size > 1024 * 1024:
            return True
        expected = model_entry.get("expected_folder")
        if expected:
            ep = self.weights_dir / expected
            if ep.is_dir() and any(ep.glob("*.onnx")):
                return True
        return False

    def get_label_map(self, task: str) -> Dict[int, Dict[str, str]]:
        spec = US_TASK_SPECS.get(task)
        if spec:
            return {int(k): dict(v) for k, v in spec["labels"].items()}
        return {}

    def download_model(
        self,
        model_entry: Dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
        mirror_prefix: str = "",
        cancel_check: Optional[Any] = None,
    ) -> Path:
        from download_utils import download_file_atomic

        url = (model_entry.get("download_url") or "").strip()
        if not url:
            raise ValueError(f"超声模型 {model_entry.get('id')} 未配置直连下载地址")
        task = str(model_entry.get("task") or "")
        spec = US_TASK_SPECS.get(task) or {}
        sub = model_entry.get("expected_folder") or spec.get("subdir") or task
        fname = spec.get("filename") or Path(url.split("?")[0]).name or "model.onnx"
        out_dir = self.weights_dir / sub
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / fname
        download_file_atomic(
            url,
            dst,
            mirror_prefix=mirror_prefix,
            sha256=model_entry.get("sha256"),
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            pct_start=10,
            pct_end=98,
            timeout=180,
            label=fname,
        )
        if progress_cb:
            progress_cb(100, f"超声权重安装完成: {dst.name}")
        return dst

    def run_inference(
        self,
        input_path: Path,
        output_dir: Path,
        task: str = "us_camus",
        params: Optional[Dict[str, Any]] = None,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> InferenceResult:
        import onnxruntime as ort

        spec = US_TASK_SPECS.get(task)
        if not spec:
            raise ValueError(f"不支持的超声 ONNX 任务: {task}")
        model_p = self._model_file(task)
        if model_p is None:
            raise FileNotFoundError(f"未找到超声权重文件：{self.weights_dir / spec['subdir'] / spec['filename']}")

        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(15, f"加载超声 ONNX 模型 {model_p.name} ...")

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        avail = set(ort.get_available_providers())
        use_providers = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(model_p), providers=use_providers)
        inp_name = sess.get_inputs()[0].name

        in_p = Path(input_path)
        src_zooms = (1.0, 1.0, 1.0)
        src_units = ("mm", "sec")
        if in_p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            im = Image.open(str(in_p))
            raw_arr = np.asarray(im)
            if raw_arr.ndim == 3 and raw_arr.shape[2] >= 3:
                # Preserve full numeric precision via luminance weighting instead of 8-bit truncation
                rgb_f = raw_arr[..., :3].astype(np.float32)
                gray = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
            else:
                gray = raw_arr.astype(np.float32)
            vol = gray[:, :, None]
            affine = np.eye(4)
        else:
            nii = nib.as_closest_canonical(nib.load(str(in_p)))
            vol = nii.get_fdata(dtype=np.float32)
            if vol.ndim == 2:
                vol = vol[:, :, None]
            elif vol.ndim == 4:
                if vol.shape[3] == 1:
                    vol = vol[..., 0]
                else:
                    raise ValueError(
                        f"暂不支持 4D 超声体积输入 {tuple(vol.shape)}，请先转换为 2D 或 3D (H×W×帧数) 序列。"
                    )
            elif vol.ndim != 3:
                raise ValueError(f"不支持的超声影像维度: {tuple(vol.shape)}")
            affine = nii.affine.copy()
            zr = nii.header.get_zooms()[:3]
            src_zooms = (
                float(zr[0]) if len(zr) > 0 and zr[0] > 0 else 1.0,
                float(zr[1]) if len(zr) > 1 and zr[1] > 0 else 1.0,
                float(zr[2]) if len(zr) > 2 and zr[2] > 0 else 1.0,
            )
            try:
                src_units = nii.header.get_xyzt_units()
            except Exception:
                src_units = ("mm", "sec")

        h, w, d = vol.shape[:3]
        sz = int(spec["size"])
        ch = int(spec["channels"])
        expected_classes = max(int(k) for k in spec["labels"].keys()) + 1
        pred_vol = np.zeros((h, w, d), dtype=np.uint8)

        if progress_cb:
            progress_cb(35, f"正在执行 {d} 帧超声推理 ({use_providers[0]})...")

        for z in range(d):
            sl = vol[:, :, z]
            pmin, pmax = float(np.percentile(sl, 1)), float(np.percentile(sl, 99.5))
            if pmax - pmin < 1e-4:
                norm = np.zeros_like(sl, dtype=np.float32)
            else:
                norm = np.clip((sl - pmin) / (pmax - pmin), 0.0, 1.0).astype(np.float32)
            # Resize directly in 32-bit float space (no 16-bit -> 8-bit saturation!)
            arr_in = np.asarray(
                Image.fromarray(norm, mode="F").resize((sz, sz), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            if ch == 1:
                x = arr_in[None, None, :, :]
            elif spec.get("norm") == "imagenet":
                x = np.stack(
                    [
                        (arr_in - 0.485) / 0.229,
                        (arr_in - 0.456) / 0.224,
                        (arr_in - 0.406) / 0.225,
                    ],
                    axis=0,
                )[None, :, :, :].astype(np.float32)
            else:
                x = np.repeat(arr_in[None, None, :, :], 3, axis=1)
            y = np.asarray(sess.run(None, {inp_name: x})[0], dtype=np.float32)
            if y.ndim != 4 or not np.isfinite(y).all():
                raise RuntimeError(f"超声 ONNX ({task}) 输出维度异常或包含 NaN/Inf: shape={y.shape}")
            # Normalize NHWC -> NCHW if model outputs channels-last
            if y.shape[1] == sz and y.shape[2] == sz and y.shape[3] <= 32:
                y = np.transpose(y, (0, 3, 1, 2))
            if spec["mode"] == "multiclass_argmax":
                if y.shape[1] != expected_classes:
                    raise RuntimeError(
                        f"超声 ONNX ({task}) 多类别输出通道数与标签表不匹配: got {y.shape[1]}, expected {expected_classes}"
                    )
                m_small = np.argmax(y[0], axis=0).astype(np.uint8)
            else:
                if y.shape[1] == 2:
                    m_small = np.argmax(y[0], axis=0).astype(np.uint8)
                elif y.shape[1] == 1:
                    # Strictly require explicit, non-empty output_activation ('logit' or 'prob')
                    if "output_activation" not in spec:
                        raise ValueError(f"超声 ONNX ({task}) 缺少必需的 output_activation 配置")
                    raw_act = spec["output_activation"]
                    if not isinstance(raw_act, str) or not raw_act.strip():
                        raise ValueError(f"超声 ONNX ({task}) 的 output_activation 必须为非空字符串: {raw_act!r}")
                    out_act = raw_act.strip().lower()
                    if out_act == "prob":
                        ymin, ymax = float(np.min(y[0, 0])), float(np.max(y[0, 0]))
                        if ymin < 0.0 or ymax > 1.0:
                            raise RuntimeError(
                                f"超声 ONNX ({task}) 声明为概率输出但数值超出 [0, 1] 范围: [{ymin:.4f}, {ymax:.4f}]"
                            )
                        thr = 0.5
                    elif out_act == "logit":
                        thr = 0.0
                    else:
                        raise ValueError(f"超声 ONNX ({task}) 未知的 output_activation 配置: {out_act!r}")
                    m_small = (y[0, 0] > thr).astype(np.uint8)
                else:
                    raise RuntimeError(f"超声 ONNX ({task}) 二分类输出通道数异常: shape={y.shape}")
            m_full = np.asarray(
                Image.fromarray(m_small, mode="L").resize((w, h), Image.Resampling.NEAREST),
                dtype=np.uint8,
            )
            pred_vol[:, :, z] = m_full

        out_nii_p = output_dir / "segmentation_multilabel.nii.gz"
        hdr = nib.Nifti1Header()
        hdr.set_data_shape(pred_vol.shape)
        hdr.set_data_dtype(np.uint8)
        hdr.set_zooms(src_zooms)
        hdr.set_xyzt_units(xyz=src_units[0] or "mm")
        hdr.set_qform(affine, code=1)
        hdr.set_sform(affine, code=1)
        nib.save(nib.Nifti1Image(pred_vol, affine, hdr), str(out_nii_p))

        if progress_cb:
            progress_cb(95, "超声 ONNX 分割完成，已输出脱敏掩膜。")

        return InferenceResult(
            engine=self.engine_id,
            task=task,
            input_path=str(input_path),
            output_dir=str(output_dir),
            primary_mask_path=str(out_nii_p),
            mask_files=[str(out_nii_p)],
            label_map=self.get_label_map(task),
            metadata={"provider": use_providers[0], "model_file": str(model_p), "frames": d},
        )
