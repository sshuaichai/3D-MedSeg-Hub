"""Package all 22 collected public-dataset model weights into clean `.segpkg.zip` + `.sha256`
archives for the GitHub Release `weights-backup-v1.0`, and record `backup_download_url` +
`backup_sha256` + `backup_size_mb` into `registry/models.json`.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_ROOT = PROJECT_ROOT / "weights"
STAGING_DIR = PROJECT_ROOT / "weights_backup_staging"
REGISTRY_PATH = PROJECT_ROOT / "registry" / "models.json"
RELEASE_TAG = "weights-backup-v1.0"
RELEASE_BASE = f"https://github.com/sshuaichai/3D-MedSeg-Hub/releases/download/{RELEASE_TAG}"

# Exact 22 collected public-dataset models (excluding private data and the 5 models already in weights-v1.0)
BACKUP_MODEL_IDS: List[str] = [
    # custom_nnunet (4)
    "nnunet_msd_lung",
    "nnunet_lidc_nodules",
    "nnunet_nsclc_radiomics",
    "mri_brainssl_tumor",
    # ultrasound (8)
    "us_busi_breast",
    "us_camus_cardiac",
    "us_echonet_dynamic",
    "us_laborview_obstetric",
    "us_ultrasam_us43d",
    "us_medsam2_heart",
    "us_ultrasam_fetal_abdomen",
    "us_pocus_aorta",
    # monai (10)
    "monai_brats_mri",
    "monai_spleen_ct",
    "monai_renal_cect",
    "monai_wholebody_ct",
    "monai_pediatric_abdomen_ct",
    "monai_btcv_swin_unetr",
    "monai_prostate_mri",
    "monai_whole_brain_mri",
    "monai_renal_unest",
    "monai_pancreas_ct",
]


def _should_skip(file_path: Path) -> bool:
    name = file_path.name
    if name in (".DS_Store", "Thumbs.db", "desktop.ini") or name.startswith(".tmp_"):
        return True
    if "__pycache__" in file_path.parts:
        return True
    # Drop redundant checkpoint_best.pth when checkpoint_final exists in the same fold dir
    if name == "checkpoint_best.pth":
        pdir = file_path.parent
        if (pdir / "checkpoint_final.pth").is_file() or (pdir / "checkpoint_final.safetensors").is_file():
            return True
    return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(2 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_license_txt(entry: Dict) -> str:
    return (
        f"3D MedSeg Hub — Public Dataset Model Backup Package\n"
        f"===================================================\n"
        f"Model ID       : {entry.get('id')}\n"
        f"Display Name   : {entry.get('name')}\n"
        f"Engine         : {entry.get('engine')} (local_subdir: {entry.get('local_subdir')})\n"
        f"Expected Folder: {entry.get('expected_folder')}\n"
        f"License        : {entry.get('license')}\n"
        f"Upstream URL   : {entry.get('upstream_url') or entry.get('download_url') or 'N/A'}\n"
        f"Training Data  : {entry.get('training_data') or 'Public academic dataset'}\n"
        f"Metrics        : {entry.get('metrics') or 'See upstream benchmark'}\n"
        f"Backup Release : {RELEASE_TAG}\n\n"
        f"NOTICE:\n"
        f"This archive is a verbatim backup mirror of publicly released academic weights\n"
        f"hosted to ensure reliable offline/fallback downloads inside 3D MedSeg Hub.\n"
        f"Original upstream copyright, attribution, and license terms remain in full force.\n"
        f"For research, educational, and clinical decision-support use only; NOT a certified\n"
        f"standalone medical device.\n"
    )


def main() -> int:
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    by_id: Dict[str, Dict] = {m["id"]: m for m in reg.get("models", [])}

    summary: List[Dict] = []
    for mid in BACKUP_MODEL_IDS:
        entry = by_id.get(mid)
        if not entry:
            raise KeyError(f"Model ID missing from registry: {mid}")
        local_sub = str(entry.get("local_subdir") or entry["engine"])
        expected = str(entry.get("expected_folder") or "")
        if not expected:
            raise ValueError(f"Model {mid} missing expected_folder")
        src_dir = WEIGHTS_ROOT / local_sub / expected
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Local weights folder missing for {mid}: {src_dir}")

        zip_name = f"{mid}_backup_v1.0.segpkg.zip"
        out_zip = STAGING_DIR / zip_name

        # Collect eligible files
        files: List[Tuple[Path, str]] = []
        for fp in sorted(src_dir.rglob("*")):
            if not fp.is_file() or _should_skip(fp):
                continue
            rel = fp.relative_to(WEIGHTS_ROOT / local_sub).as_posix()
            files.append((fp, rel))
        if not files:
            raise RuntimeError(f"No weight files found in {src_dir}")

        manifest = {
            "schema_version": "2.0",
            "model_id": mid,
            "name": entry.get("name"),
            "engine": entry.get("engine"),
            "local_subdir": local_sub,
            "expected_folder": expected,
            "expected_folders": [expected],
            "license": entry.get("license", ""),
            "upstream_url": entry.get("upstream_url") or entry.get("download_url") or "",
            "backup_release": RELEASE_TAG,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

        # Reuse zip if already packaged with exact file count & sidecar? No, build cleanly or check fast
        # Use ZIP_STORED for already-compressed binary weights (.pth/.pt/.onnx/.safetensors) or DEFLATED for json/yaml/txt
        with zipfile.ZipFile(out_zip, "w", allowZip64=True) as zf:
            zf.writestr("segpkg_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2), compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("LICENSE.txt", _build_license_txt(entry), compress_type=zipfile.ZIP_DEFLATED)
            for fp, rel in files:
                ext = fp.suffix.lower()
                # .pth/.pt/.zip are already zip-compressed; .onnx/.safetensors compress modestly with level 1
                ctype = zipfile.ZIP_STORED if ext in (".pth", ".pt", ".zip", ".gz", ".ts") else zipfile.ZIP_DEFLATED
                zf.write(fp, arcname=rel, compress_type=ctype)

        sha_hex = _sha256_file(out_zip)
        size_mb = round(out_zip.stat().st_size / (1024 * 1024), 1)
        if size_mb > 1950.0:
            raise RuntimeError(f"Archive exceeds GitHub Release 2GB limit: {zip_name} ({size_mb} MB)")

        sidecar = out_zip.with_suffix(out_zip.suffix + ".sha256")
        sidecar.write_text(f"{sha_hex}  {zip_name}\n", encoding="utf-8")

        backup_url = f"{RELEASE_BASE}/{zip_name}"
        entry["backup_download_url"] = backup_url
        entry["backup_sha256"] = sha_hex
        entry["backup_size_mb"] = size_mb
        entry["backup_release_tag"] = RELEASE_TAG

        summary.append({
            "model_id": mid,
            "name": entry.get("name"),
            "engine": entry.get("engine"),
            "local_subdir": local_sub,
            "expected_folder": expected,
            "license": entry.get("license"),
            "zip_name": zip_name,
            "size_mb": size_mb,
            "sha256": sha_hex,
            "backup_url": backup_url,
            "files_count": len(files),
        })
        print(f"PACKAGED [{len(summary):02d}/{len(BACKUP_MODEL_IDS)}] {zip_name:44s} {size_mb:7.1f} MB  sha={sha_hex[:12]}  files={len(files)}")

    reg["updated_at"] = datetime.now().strftime("%Y-%m-%d")
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (STAGING_DIR / "backup_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    total_mb = sum(x["size_mb"] for x in summary)
    print(f"DONE_ALL count={len(summary)} total_mb={total_mb:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
