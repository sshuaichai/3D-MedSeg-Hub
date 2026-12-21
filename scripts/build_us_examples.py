"""
Extract REAL public CAMUS 4CH + 2CH cardiac echocardiography cine sequences
from HuggingFace (`zeahub/camus-sample`), run our REAL installed ONNX models
(`us_camus_cardiac` & `us_echonet_dynamic`) plus stage the real 3-structure expert
annotation (LV / Myocardium / LA), and save de-identified NIfTI + fusion previews +
manifests into assets/public_samples/ & sample_cases/.
"""

from __future__ import annotations

import json
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import hdf5plugin  # noqa: F401 - registers Blosc filter 32001 for CAMUS HDF5
import h5py
import nibabel as nib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PUB = ROOT / "assets" / "public_samples"
FE_PUB = ROOT / "frontend" / "assets" / "public_samples"
SAMPLES = ROOT / "sample_cases"
CACHE_DL = ROOT / "cache" / "us_downloads"
CACHE_DL.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "backend"))
from analysis import compute_clinical_biomarkers, compute_mask_statistics
from engines.ultrasound_onnx_engine import UltrasoundONNXEngine
from report_generator import LABEL_LUT, label_ids_to_lut_indices


def _download(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 100_000:
        print("REUSE_DL:", dst.name, flush=True)
        return dst
    print("DOWNLOADING:", url, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "SegTool-PublicSample"})
    with urllib.request.urlopen(req, timeout=90) as r:
        dst.write_bytes(r.read())
    print("DOWNLOADED:", dst.name, dst.stat().st_size, flush=True)
    return dst


def _extract_camus_cine_and_gt(h5_path: Path) -> Tuple[np.ndarray, np.ndarray, list]:
    """Return (cine_u8 (T, H, W), gt_mask (T, H, W) uint8, label_names)."""
    with h5py.File(str(h5_path), "r") as f:
        img = np.asarray(f["tracks/track_0/data/image/values"], dtype=np.float32)  # (T, H, W)
        lo, hi = float(np.percentile(img, 1.0)), float(np.percentile(img, 99.5))
        if hi <= lo:
            hi = lo + 1.0
        cine_u8 = np.clip((img - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)

        seg_raw = np.asarray(f["tracks/track_0/data/segmentation/values"])  # (T, H, W, C) bool
        lbl_raw = [x.decode("utf-8", errors="ignore") if isinstance(x, (bytes, bytearray)) else str(x) for x in f["tracks/track_0/data/segmentation/labels"]]
        # Convert one-hot / multi-channel bool (bg=0, LV=1, MYO=2, LA=3) -> single integer label map
        gt = np.zeros(seg_raw.shape[:3], dtype=np.uint8)
        for ch in range(1, seg_raw.shape[-1]):
            gt[seg_raw[..., ch] > 0] = np.uint8(ch)
        print(f"EXTRACTED {h5_path.name}: cine={cine_u8.shape} gt_classes={np.unique(gt).tolist()} labels={lbl_raw}", flush=True)
        return cine_u8, gt, lbl_raw


def _save_cine_nifti(cine_thw: np.ndarray, out_nii: Path, is_mask: bool = False) -> Path:
    """Save (T, H, W) cine as de-identified NIfTI (W, H, T) upright in MPR axial plane."""
    out_nii.parent.mkdir(parents=True, exist_ok=True)
    # Match BUSI convention so np.rot90(vol[:,:,z]) displays upright!
    frames = [np.rot90(cine_thw[t], k=-1) for t in range(cine_thw.shape[0])]
    vol = np.stack(frames, axis=2)
    dtype = np.uint8 if is_mask else np.float32
    vol = vol.astype(dtype)
    aff = np.diag([0.22, 0.22, 0.8, 1.0])
    hdr = nib.Nifti1Header()
    hdr.set_data_shape(vol.shape)
    hdr.set_data_dtype(dtype)
    hdr.set_zooms((0.22, 0.22, 0.8))
    hdr.set_xyzt_units(xyz="mm")
    hdr.set_qform(aff, code=1)
    hdr.set_sform(aff, code=1)
    hdr["descrip"] = b""
    hdr["aux_file"] = b""
    hdr["db_name"] = b""
    hdr["intent_name"] = b""
    hdr.extensions.clear()
    nib.save(nib.Nifti1Image(vol, aff, header=hdr), str(out_nii))
    return out_nii


def _save_us_fusion_png(img_u8: np.ndarray, mask_2d: np.ndarray, out_png: Path) -> None:
    rgb = np.stack([img_u8, img_u8, img_u8], axis=-1).astype(np.float32)
    fg = mask_2d > 0
    if np.any(fg):
        ov = LABEL_LUT[label_ids_to_lut_indices(mask_2d[fg])].astype(np.float32)
        rgb[fg] = rgb[fg] * 0.45 + ov * 0.55
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    canvas = Image.new("RGB", (640, 480), (8, 13, 21))
    im.thumbnail((620, 460), Image.Resampling.LANCZOS)
    canvas.paste(im, ((640 - im.width) // 2, (480 - im.height) // 2))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, optimize=True)


def _write_us_manifest(
    demo_id: str,
    title: str,
    subtitle: str,
    model_id: str,
    vol_nii: Path,
    mask_nii: Path,
    lm: Dict[int, Dict[str, str]],
    preview_name: str,
) -> None:
    rows = compute_mask_statistics(vol_nii, mask_nii, label_names=lm, modality="US")
    bio = compute_clinical_biomarkers(rows, vol_nii, mask_nii, modality="US", hu_verified=False)
    manifest = {
        "demo_id": demo_id,
        "title": title,
        "modality": "US",
        "model_id": model_id,
        "subtitle": subtitle,
        "working_input": str(vol_nii),
        "deidentified_mask_path": str(mask_nii),
        "overlay_mask_path": str(mask_nii),
        "preview_url": f"/assets/public_samples/{preview_name}",
        "label_map": {str(k): v for k, v in lm.items()},
        "statistics": rows,
        "biomarkers": bio,
        "phi_clean": True,
        "structures_count": len(rows),
    }
    mp = SAMPLES / f"demo_{demo_id}_manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"US_DEMO_DONE {demo_id}: structures={len(rows)} preview={preview_name}", flush=True)


def _run_onnx_on_cine(eng: UltrasoundONNXEngine, cine_thw: np.ndarray, task: str, tmp_dir: Path) -> Tuple[np.ndarray, Dict[int, Dict[str, str]]]:
    """Run REAL ONNX model on upright (T, H, W) ultrasound cine frames, returning upright (T, H, W) uint8 mask."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    masks = []
    lmap: Dict[int, Dict[str, str]] = {}
    for t in range(cine_thw.shape[0]):
        fp = tmp_dir / f"frame_{t:03d}.png"
        Image.fromarray(cine_thw[t], mode="L").save(fp)
        res = eng.run_inference(fp, tmp_dir / f"out_{t:03d}", task=task)
        lmap = {int(k): v for k, v in (res.label_map or {}).items()}
        m = np.rint(np.asarray(nib.load(res.primary_mask_path).dataobj)).astype(np.uint8)
        m2d = m[:, :, 0] if m.ndim == 3 else m
        if m2d.shape != cine_thw[t].shape:
            m2d = np.array(Image.fromarray(m2d, mode="L").resize((cine_thw[t].shape[1], cine_thw[t].shape[0]), Image.Resampling.NEAREST))
        masks.append(m2d)
    return np.stack(masks, axis=0), lmap


def main() -> int:
    eng = UltrasoundONNXEngine(ROOT / "weights" / "ultrasound", project_root=ROOT)

    # 1. CAMUS 4CH cardiac echo -> REAL us_camus_cardiac ONNX inference + 3-class expert GT
    h5_4ch = _download(
        "https://huggingface.co/datasets/zeahub/camus-sample/resolve/main/val/patient0401/patient0401_4CH_half_sequence.hdf5",
        CACHE_DL / "patient0401_4CH_half_sequence.hdf5",
    )
    cine4, gt4, _lbls4 = _extract_camus_cine_and_gt(h5_4ch)
    d4 = PUB / "us_camus_cardiac"
    d4.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cine4[0], mode="L").save(d4 / "camus_4ch_ed_frame.png")
    vol4 = _save_cine_nifti(cine4, d4 / "us_camus_4ch_cine.nii.gz", is_mask=False)

    # Run REAL installed us_camus_cardiac ONNX model on upright frames!
    tmp4 = d4 / "_infer_tmp"
    pred4_thw, lm4 = _run_onnx_on_cine(eng, cine4, "us_camus", tmp4)
    shutil.rmtree(tmp4, ignore_errors=True)
    # Compute real LV Dice vs CAMUS expert GT on annotated ED/ES frames to verify spatial alignment!
    ann4 = np.any(gt4 > 0, axis=(1, 2))
    gt_lv = gt4[ann4] == 1
    pr_lv = pred4_thw[ann4] == 1
    lv_dice = float(2.0 * np.sum(gt_lv & pr_lv) / max(1, np.sum(gt_lv) + np.sum(pr_lv)))
    gt_myo = gt4[ann4] == 2
    pr_myo = pred4_thw[ann4] == 2
    myo_dice = float(2.0 * np.sum(gt_myo & pr_myo) / max(1, np.sum(gt_myo) + np.sum(pr_myo)))
    print(f"CAMUS_4CH_ONNX_VERIFY (annotated frames={int(ann4.sum())}): LV_Dice={lv_dice:.3f}, MYO_Dice={myo_dice:.3f}, classes={np.unique(pred4_thw).tolist()}", flush=True)

    pred4 = _save_cine_nifti(pred4_thw, d4 / "us_camus_4ch_onnx_mask.nii.gz", is_mask=True)
    _save_us_fusion_png(cine4[0], pred4_thw[0], PUB / "public_us_camus_cardiac_fusion.png")
    shutil.copy2(PUB / "public_us_camus_cardiac_fusion.png", FE_PUB / "public_us_camus_cardiac_fusion.png")
    _write_us_manifest(
        "us_camus_cardiac",
        "超声 · 心脏四腔心 (CAMUS ONNX 实测)",
        f"真实公开 CAMUS 4CH 15帧心动周期超声 + Augmented-CAMUS ONNX 实时推理（左室 Dice {lv_dice:.2f} / 心肌 {myo_dice:.2f}）。",
        "us_camus_cardiac",
        vol4,
        pred4,
        lm4,
        "public_us_camus_cardiac_fusion.png",
    )

    # Also save 3-class expert GT (LV + Myocardium + Left Atrium) as a distinct clinical reference demo
    gt4_nii = _save_cine_nifti(gt4, d4 / "us_camus_4ch_gt3_mask.nii.gz", is_mask=True)
    lm_gt = {
        1: {"key": "lv_cavity", "en": "left ventricle cavity (LV)", "zh": "左心室腔 (LV)"},
        2: {"key": "lv_myocardium", "en": "left ventricular myocardium (MYO)", "zh": "左室心肌 (MYO)"},
        3: {"key": "left_atrium", "en": "left atrium (LA)", "zh": "左心房 (LA)"},
    }
    _save_us_fusion_png(cine4[0], gt4[0], PUB / "public_us_camus_gt3_fusion.png")
    shutil.copy2(PUB / "public_us_camus_gt3_fusion.png", FE_PUB / "public_us_camus_gt3_fusion.png")
    _write_us_manifest(
        "us_camus_gt3",
        "超声 · 心脏四腔心三结构 (LV/心肌/左房)",
        "真实公开 CAMUS 4CH 15帧心动周期超声 + 专家标注三结构（左心室腔、左室心肌、左心房）。",
        "us_camus_cardiac",
        vol4,
        gt4_nii,
        lm_gt,
        "public_us_camus_gt3_fusion.png",
    )

    # 2. CAMUS 4CH cardiac echo -> REAL us_echonet_dynamic ONNX inference (EchoNet-Dynamic is trained on Apical 4CH!)
    d2 = PUB / "us_echonet_cardiac"
    d2.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cine4[0], mode="L").save(d2 / "echonet_4ch_ed_frame.png")
    vol2 = _save_cine_nifti(cine4, d2 / "us_echonet_4ch_cine.nii.gz", is_mask=False)
    tmp2 = d2 / "_infer_tmp"
    pred2_thw, lm2 = _run_onnx_on_cine(eng, cine4, "us_echonet", tmp2)
    shutil.rmtree(tmp2, ignore_errors=True)
    ann2 = np.any(gt4 > 0, axis=(1, 2))
    gt2_lv = gt4[ann2] == 1
    pr2_lv = pred2_thw[ann2] == 1
    echo_dice = float(2.0 * np.sum(gt2_lv & pr2_lv) / max(1, np.sum(gt2_lv) + np.sum(pr2_lv)))
    print(f"ECHONET_4CH_VERIFY (annotated frames={int(ann2.sum())}): LV_Dice={echo_dice:.3f}, fg_vox={int(pr2_lv.sum())}", flush=True)
    pred2 = _save_cine_nifti(pred2_thw, d2 / "us_echonet_lv_onnx_mask.nii.gz", is_mask=True)
    _save_us_fusion_png(cine4[0], pred2_thw[0], PUB / "public_us_echonet_lv_fusion.png")
    shutil.copy2(PUB / "public_us_echonet_lv_fusion.png", FE_PUB / "public_us_echonet_lv_fusion.png")
    _write_us_manifest(
        "us_echonet_lv",
        "超声 · 心尖四腔左室 (EchoNet ONNX 实测)",
        f"真实公开 CAMUS 4CH 15帧心动周期超声 + EchoNet-Dynamic ONNX 实时左室腔分割（ED/ES Dice {echo_dice:.2f}）。",
        "us_echonet_dynamic",
        vol2,
        pred2,
        lm2,
        "public_us_echonet_lv_fusion.png",
    )

    # 3. BUSI Breast Malignant Lesion (from HuggingFace kasumi222/busigt)
    print("FETCHING real public BUSI malignant breast ultrasound from HF kasumi222/busigt...", flush=True)
    import base64
    import io

    url_busi = "https://datasets-server.huggingface.co/rows?dataset=kasumi222%2Fbusigt&config=default&split=train&offset=455&length=6"
    req = urllib.request.Request(url_busi, headers={"User-Agent": "SegTool-PublicSample"})
    with urllib.request.urlopen(req, timeout=30) as r:
        rows_b = json.loads(r.read().decode()).get("rows", [])
    chosen_img = None
    chosen_msk = None
    chosen_idx = -1
    for item in rows_b:
        row = item.get("row", {})
        pb = base64.b64decode(row["pixel_values"]["bytes"])
        mb = base64.b64decode(row["label"]["bytes"])
        im = np.asarray(Image.open(io.BytesIO(pb)).convert("L"), dtype=np.uint8)
        mk = (np.asarray(Image.open(io.BytesIO(mb)).convert("L"), dtype=np.uint8) > 0).astype(np.uint8)
        frac = float(mk.mean())
        if 0.04 <= frac <= 0.25 and im.shape[0] >= 256 and im.shape[1] >= 256:
            chosen_img, chosen_msk, chosen_idx = im, mk, int(item.get("row_idx", -1))
            break
    if chosen_img is not None and chosen_msk is not None:
        db = PUB / "us_busi_malignant"
        db.mkdir(parents=True, exist_ok=True)
        Image.fromarray(chosen_img, mode="L").save(db / "busi_malignant_image.png")
        Image.fromarray((chosen_msk * 255).astype(np.uint8), mode="L").save(db / "busi_malignant_mask.png")
        # Create a 9-slice pseudo-volume sweep (matching existing BUSI benign convention for MPR + 3D relief)
        # Keep true 2D frame crisp in center slices
        cine_b = np.repeat(chosen_img[None, :, :], 9, axis=0)
        msk_b = np.repeat(chosen_msk[None, :, :], 9, axis=0)
        vb = _save_cine_nifti(cine_b, db / "us_busi_malignant_volume.nii.gz", is_mask=False)
        mb_nii = _save_cine_nifti(msk_b, db / "us_busi_malignant_mask.nii.gz", is_mask=True)
        _save_us_fusion_png(chosen_img, chosen_msk, PUB / "public_us_busi_malignant_fusion.png")
        shutil.copy2(PUB / "public_us_busi_malignant_fusion.png", FE_PUB / "public_us_busi_malignant_fusion.png")
        lm_b = {1: {"key": "breast_malignant_lesion", "en": "malignant breast tumor (BUSI)", "zh": "乳腺恶性肿瘤病灶 (BUSI)"}}
        _write_us_manifest(
            "us_busi_malignant",
            "超声 · 乳腺恶性肿瘤病灶 (BUSI 公开库)",
            f"真实公开 BUSI 乳腺超声病例（row #{chosen_idx}，形态不规则恶性占位 + 专家标注边界）。",
            "us_ultrasam_us43d",
            vb,
            mb_nii,
            lm_b,
            "public_us_busi_malignant_fusion.png",
        )
    else:
        print("WARN: Could not select BUSI malignant sample", flush=True)

    print("ALL ULTRASOUND REAL EXAMPLES COMPLETE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
