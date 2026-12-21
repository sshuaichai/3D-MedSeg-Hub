"""
End-to-End Thin-Slice Chest/Abdomen CT -> DICOM ->
GPU TotalSegmentator 1.5mm HD -> De-identified Transparent Outputs + Real 3D STL Meshes Verification Script.

Pass source NIfTI via CLI arg or `MEDSEG_DEMO_SOURCE_CT` (defaults to bundled public sample).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from analysis import (
    compute_clinical_biomarkers,
    compute_mask_statistics,
    export_statistics_to_csv,
    export_statistics_to_excel,
    export_statistics_to_json,
)
from case_store import CaseStore
from image_io import load_or_convert_to_nifti
from mesh_export import export_mask_to_meshes
from privacy_export import (
    compute_dir_sha256_manifest,
    export_transparent_overlay_pngs,
    save_deidentified_nifti_mask,
    verify_no_phi_leak,
)
from report_generator import generate_html_report
from runtime_manager import resolve_engine_python
from worker_runner import SubprocessEngineRunner


SOURCE_CT = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(
        os.environ.get(
            "MEDSEG_DEMO_SOURCE_CT",
            str(PROJECT_ROOT / "assets" / "public_samples" / "ct_ribfrac10" / "ct_ribfrac10_volume.nii.gz"),
        )
    )
)
PLANTED_PHI = ["DEMO^PHI_TEST", "SECRET_ID_12345", "SECRET_CLINIC"]


def write_real_ct_dicom_series(src_nifti: Path, out_dir: Path, max_slices: int = 400) -> Path:
    """Convert real thin-slice chest/abdomen CT NIfTI into a multi-slice DICOM series with synthetic PHI tags."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = sitk.ReadImage(str(src_nifti))
    img = sitk.DICOMOrient(img, "LPS")
    size = img.GetSize()
    if size[2] > max_slices:
        start_z = (size[2] - max_slices) // 2
        img = img[:, :, start_z : start_z + max_slices]

    img = sitk.Cast(sitk.Clamp(img, lowerBound=-1024, upperBound=3071), sitk.sitkInt16)
    spacing = img.GetSpacing()
    direction = img.GetDirection()

    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    series_uid = "1.2.826.0.1.3680043.8.498.902026122101"
    study_uid = "1.2.826.0.1.3680043.8.498.902026122100"

    for i in range(img.GetDepth()):
        sl = img[:, :, i]
        pos = img.TransformIndexToPhysicalPoint((0, 0, i))
        sl.SetMetaData("0008|0060", "CT")
        sl.SetMetaData("0008|103e", "RibFrac10 Chest-Abdomen CT Public Demo")
        sl.SetMetaData("0008|0080", PLANTED_PHI[2])
        sl.SetMetaData("0010|0010", PLANTED_PHI[0])
        sl.SetMetaData("0010|0020", PLANTED_PHI[1])
        sl.SetMetaData("0020|000d", study_uid)
        sl.SetMetaData("0020|000e", series_uid)
        sl.SetMetaData("0020|0013", str(i + 1))
        sl.SetMetaData("0020|0032", "\\".join(f"{v:.6f}" for v in pos))
        sl.SetMetaData("0020|0037", "\\".join(f"{v:.6f}" for v in direction[:6]))
        sl.SetMetaData("0018|0050", f"{spacing[2]:.4f}")
        sl.SetMetaData("0028|0030", f"{spacing[1]:.6f}\\{spacing[0]:.6f}")
        sl.SetMetaData("0028|1052", "0")
        sl.SetMetaData("0028|1053", "1")
        writer.SetFileName(str(out_dir / f"slice_{i:04d}.dcm"))
        writer.Execute(sl)

    return out_dir


def main() -> int:
    if not SOURCE_CT.exists():
        print(f"ERROR: Source real CT not found: {SOURCE_CT}", file=sys.stderr)
        return 1

    sample_root = PROJECT_ROOT / "sample_cases"
    dicom_dir = sample_root / "real_ct_dicom_demo"
    out_dir = sample_root / "real_ct_demo_output"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Preparing full thin-slice DICOM series from public RibFrac10 CT (source strictly read-only)...")
    write_real_ct_dicom_series(SOURCE_CT, dicom_dir, max_slices=400)
    dcm_hashes_before = compute_dir_sha256_manifest(dicom_dir, exts=(".dcm",))
    print(f"      DICOM slices: {len(dcm_hashes_before)} | SHA-256 snapshot recorded.")

    print("[2/6] Loading DICOM series read-only -> working NIfTI in output dir...")
    working_nifti, io_meta = load_or_convert_to_nifti(dicom_dir, out_dir / "working_input.nii.gz")
    print(f"      Modality={io_meta['modality']} hu_verified={io_meta.get('hu_verified')} shape={io_meta['size']} spacing={io_meta['spacing']}")

    print("[3/6] Running REAL RTX 5060 GPU TotalSegmentator v2 1.5mm HD (all 5 sub-models 291-295, fast=False)...")
    cfg = json.loads((PROJECT_ROOT / "config" / "app_config.json").read_text(encoding="utf-8"))
    ts_py = resolve_engine_python("totalsegmentator", app_config=cfg, cache_path=PROJECT_ROOT / "cache" / "runtime_probe.json")
    print(f"      Engine Python: {ts_py['executable']} (CUDA={ts_py.get('cuda_available')})")
    runner = SubprocessEngineRunner(PROJECT_ROOT)
    t0 = time.time()
    res = runner.run_job(
        python_executable=ts_py["executable"],
        payload={
            "action": "infer",
            "engine": "totalsegmentator",
            "weights_dir": str((PROJECT_ROOT / "weights" / "totalsegmentator").resolve()),
            "input_path": str(working_nifti),
            "output_dir": str(out_dir),
            "task": "total",
            "params": {"fast": False, "device": "gpu"},
        },
        progress_cb=lambda p, m: print(f"      [{p:3d}%] {m}"),
    )
    elapsed = round(time.time() - t0, 2)
    raw_mask = Path(res["primary_mask_path"])
    label_map = {int(k): v for k, v in (res.get("label_map") or {}).items()}
    print(f"      GPU 1.5mm HD inference finished in {elapsed}s -> {raw_mask.name}")

    print("[4/6] Exporting de-identified transparent NIfTI + RGBA PNG overlays + ALL real 3D STL meshes + Blender script...")
    deid_mask = out_dir / "segmentation_deidentified_transparent.nii.gz"
    deid_info = save_deidentified_nifti_mask(raw_mask, deid_mask)
    trans_info = export_transparent_overlay_pngs(deid_mask, out_dir / "transparent_overlays")

    rows = compute_mask_statistics(working_nifti, deid_mask, label_names=label_map, modality="CT")
    bio = compute_clinical_biomarkers(rows, working_nifti, deid_mask, modality="CT", hu_verified=bool(io_meta.get("hu_verified", True)))
    meta = {
        "应用名称": "3D MedSeg Hub v3.0",
        "案例来源": "公开 RibFrac10 胸腹薄层 CT (DICOM 序列只读实测，非 KiTS)",
        "分割引擎": "totalsegmentator",
        "任务": "total (1.5mm 高清全量 5 模型 291–295)",
        "执行硬件": "NVIDIA RTX 5060 GPU",
        "耗时": f"{elapsed}s",
        "脱敏状态": "已清除全部头信息，背景严格 0 / Alpha=0 透明",
        "clinical_disclaimer": cfg.get("clinical_disclaimer", ""),
    }
    xlsx_p = export_statistics_to_excel(rows, out_dir / "segmentation_statistics.xlsx", meta=meta, biomarkers=bio)
    export_statistics_to_csv(rows, out_dir / "segmentation_statistics.csv")
    export_statistics_to_json(rows, out_dir / "segmentation_statistics.json", biomarkers=bio, meta=meta)
    html_p = generate_html_report(out_dir / "clinical_report.html", working_nifti, deid_mask, rows, bio, meta)

    # Export all segmented structures as real 3D STL meshes + Blender Cycles render script
    all_lids = [r["label_id"] for r in sorted(rows, key=lambda x: x["volume_ml"], reverse=True)]
    mesh_manifest = export_mask_to_meshes(
        deid_mask,
        out_dir,
        label_map=label_map,
        formats=("stl",),
        selected_labels=all_lids,
        smooth_iterations=4,
    )

    print("[5/6] Running strict READ-ONLY SHA-256, zero-PHI, and alpha=0 transparency assertions...")
    dcm_hashes_after = compute_dir_sha256_manifest(dicom_dir, exts=(".dcm",))
    assert dcm_hashes_before == dcm_hashes_after, "FAIL: Source DICOM files were modified!"

    for pname, st in trans_info["stats"].items():
        assert st["bg_alpha_max"] == 0, f"FAIL: {pname} background alpha not 0 ({st['bg_alpha_max']})"
        assert st["fg_pixels"] > 0, f"FAIL: {pname} has zero foreground pixels"

    check_files = [deid_mask, xlsx_p, html_p, out_dir / "segmentation_statistics.json"]
    check_files.extend(Path(p) for p in trans_info["files"].values())
    if mesh_manifest.get("merged_files", {}).get("stl"):
        check_files.append(Path(mesh_manifest["merged_files"]["stl"]))
    phi_check = verify_no_phi_leak(check_files, PLANTED_PHI)
    assert phi_check["clean"], f"FAIL: PHI leak detected: {phi_check['phi_hits']}"
    assert len(rows) >= 40, f"FAIL: Expected >=40 real human structures from 1.5mm HD, got {len(rows)}"

    print("[6/6] Updating demo manifest & SQLite archive entry...")
    store = CaseStore(PROJECT_ROOT / "records" / "cases.db")
    cid = store.add_case(
        {
            "modality": "CT",
            "input_path": str(dicom_dir),
            "input_name": "RibFrac10_ThoracoAbdomen_1.5mmHD (已脱敏)",
            "engine": "totalsegmentator",
            "task": "total",
            "status": "completed",
            "elapsed_sec": elapsed,
            "num_structures": len(rows),
            "output_dir": str(out_dir),
            "working_input": str(working_nifti),
            "primary_mask_path": str(deid_mask),
            "excel_path": str(xlsx_p),
            "html_report_path": str(html_p),
            "mesh_dir": mesh_manifest["mesh_dir"],
            "summary": bio,
        }
    )

    manifest = {
        "case_id": cid,
        "dataset": "Dataset102_RibIDv1 / RibFrac10 (公开胸腹薄层 CT)",
        "title": "RibFrac10 真实胸腹薄层 CT (DICOM · TotalSegmentator v2 1.5mm HD 实测)",
        "elapsed_sec": elapsed,
        "num_structures": len(rows),
        "working_input": str(working_nifti),
        "deidentified_mask_path": str(deid_mask),
        "deid_info": deid_info,
        "transparent_dir": trans_info["out_dir"],
        "transparent_files": trans_info["files"],
        "transparent_stats": trans_info["stats"],
        "output_dir": str(out_dir),
        "excel_path": str(xlsx_p),
        "html_report_path": str(html_p),
        "mesh_dir": mesh_manifest["mesh_dir"],
        "blender_script": mesh_manifest.get("blender_script"),
        "source_sha256_verified": True,
        "dicom_slices_verified": len(dcm_hashes_after),
        "phi_clean": True,
        "label_map": {str(k): v for k, v in label_map.items()},
        "stats": rows,
        "biomarkers": bio,
    }
    (sample_root / "demo_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== REAL 1.5mm HD THORACOABDOMINAL GPU VERIFICATION PASSED ===")
    print(f"Structures segmented: {len(rows)} | Elapsed: {elapsed}s")
    print(f"DICOM slices untouched (SHA-256 verified): {len(dcm_hashes_after)}")
    print(f"PHI leak check (0 hits across {phi_check['checked_files']} files): CLEAN")
    print(f"Transparent overlays bg_alpha_max: { {k: v['bg_alpha_max'] for k, v in trans_info['stats'].items()} }")
    print(f"Top 10 structures: {[(r['structure_name_zh'], r['volume_ml']) for r in sorted(rows, key=lambda x: x['volume_ml'], reverse=True)[:10]]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
