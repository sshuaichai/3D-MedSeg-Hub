"""Package locally-adapted public nnU-Net weights into SHA-256 verified `.segpkg.zip`
assets for GitHub Releases (`weights-v1.0`), with explicit LICENSE.txt & attribution,
and optionally update `registry/models.json` with exact `download_url`, `sha256`, and `size_mb`.

Usage:
  python scripts/package_public_weights_release.py --repo sshuaichai/3D-MedSeg-Hub --tag weights-v1.0 --update-registry
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PUBLIC_ADAPTED_WEIGHTS: List[Dict[str, Any]] = [
    {
        "model_id": "kits23_kidney_tumor",
        "folder": "Dataset220_KiTS23",
        "asset_name": "Dataset220_KiTS23.segpkg.zip",
        "license": "CC-BY-NC-SA-4.0",
        "upstream": "https://huggingface.co/abhishek1402/project23d-kits23-nnunet (KiTS23 Challenge, Heller et al., 2023)",
        "notes": "Re-packaged into standard nnU-Net v2 Dataset220_KiTS23 layout (plans.json + dataset.json + fold_0/checkpoint_final.pth) for 1-click auto-download. Non-commercial research/educational use under CC-BY-NC-SA-4.0.",
    },
    {
        "model_id": "nnunet_synapse_180",
        "folder": "Dataset180_Synapse",
        "asset_name": "Dataset180_Synapse.segpkg.zip",
        "license": "CC-BY-4.0",
        "upstream": "https://www.synapse.org/#!Synapse:syn3193805 (MICCAI BTCV/Synapse Multi-Organ CT, Landman et al., 2015; trained with nnU-Net v2 Apache-2.0)",
        "notes": "Inference-only checkpoint_final.pth + plans.json + dataset.json packaged for 1-click auto-download. Attribution required under CC-BY-4.0.",
    },
    {
        "model_id": "nnunet_brats2020_368",
        "folder": "Dataset368_BraTS2020",
        "asset_name": "Dataset368_BraTS2020.segpkg.zip",
        "license": "CC-BY-4.0",
        "upstream": "https://www.med.upenn.edu/cbica/brats2020/ (BraTS 2020 Multi-Modal Brain Tumor MRI, Menze/Bakas et al.; trained with nnU-Net v2 Apache-2.0)",
        "notes": "Inference-only fold_0/checkpoint_final.pth + plans.json + dataset.json packaged for 1-click auto-download. Research/educational use under CC-BY-4.0.",
    },
    {
        "model_id": "us_breast_nnunet_candidate",
        "folder": "Dataset101_Breast_US",
        "asset_name": "Dataset101_Breast_US.segpkg.zip",
        "license": "MIT",
        "upstream": "https://huggingface.co/veyselozdemir/nnUNet-Breast-Cancer-Ultrasound (BUSI Breast Ultrasound, Al-Dhabyani et al., 2020)",
        "notes": "Re-packaged into complete nnU-Net v2 Dataset101_Breast_US layout (plans.json + dataset.json + fold_all/checkpoint_final.pth) under MIT License.",
    },
    {
        "model_id": "us_camus_nnunet_echogains",
        "folder": "Dataset405_CAMUS_EchoGAINS",
        "asset_name": "Dataset405_CAMUS_EchoGAINS.segpkg.zip",
        "license": "CC-BY-SA-4.0",
        "upstream": "https://huggingface.co/gillesvdv/nnU-Net_CAMUS_EchoGAINS (CAMUS Echocardiography, Leclerc et al., IEEE TMI 2019)",
        "notes": "Re-packaged with top-level Dataset405_CAMUS_EchoGAINS/ wrapper + inference checkpoint_final.pth + training log under CC-BY-SA-4.0.",
    },
]

# Skip redundant duplicate checkpoint_best.pth when checkpoint_final.pth is present (halves download size!)
SKIP_FILENAMES = {"checkpoint_best.pth", "Thumbs.db", ".DS_Store"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="sshuaichai/3D-MedSeg-Hub")
    parser.add_argument("--tag", default="weights-v1.0")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "weights_release_staging"))
    parser.add_argument("--update-registry", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_custom = PROJECT_ROOT / "weights" / "custom_nnunet"
    models_p = PROJECT_ROOT / "registry" / "models.json"
    reg = json.loads(models_p.read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in reg.get("models", [])}

    results: List[Dict[str, Any]] = []
    for item in PUBLIC_ADAPTED_WEIGHTS:
        mid = item["model_id"]
        folder = item["folder"]
        src_dir = weights_custom / folder
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Missing local weight folder: {src_dir}")
        has_final = any(src_dir.rglob("checkpoint_final.pth"))
        if not has_final:
            raise FileNotFoundError(f"Missing checkpoint_final.pth inside {src_dir}")

        out_zip = out_dir / item["asset_name"]
        entry = by_id.get(mid, {})
        manifest = {
            "schema_version": "2.0",
            "model_id": mid,
            "name": entry.get("name", mid),
            "engine": "custom_nnunet",
            "subproject": "nnunet_v2",
            "version": entry.get("version", "1.0.0"),
            "license": item["license"],
            "upstream": item["upstream"],
            "expected_folders": [folder],
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        license_txt = (
            f"Model ID: {mid}\n"
            f"Folder: {folder}\n"
            f"License: {item['license']}\n"
            f"Upstream Source: {item['upstream']}\n"
            f"Packaging Notes: {item['notes']}\n\n"
            f"Disclaimer: For research, education, and clinical decision support reference only.\n"
            f"Not approved as an independent medical device for standalone clinical diagnosis.\n"
        )

        # Use ZIP_DEFLATED level 1 (PyTorch .pth weights are already entropy-dense; level 1 is 5x faster & compact)
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            zf.writestr("segpkg_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            zf.writestr(f"{folder}/LICENSE.txt", license_txt)
            for fp in sorted(src_dir.rglob("*")):
                if not fp.is_file():
                    continue
                if fp.name in SKIP_FILENAMES:
                    continue
                arc = fp.relative_to(weights_custom).as_posix()
                zf.write(fp, arcname=arc)

        digest = sha256_file(out_zip)
        size_mb = round(out_zip.stat().st_size / (1024 * 1024), 1)
        (out_dir / f"{out_zip.name}.sha256").write_text(f"{digest}  {out_zip.name}\n", encoding="utf-8")

        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{item['asset_name']}"
        results.append({
            "model_id": mid,
            "folder": folder,
            "asset_name": item["asset_name"],
            "license": item["license"],
            "upstream": item["upstream"],
            "size_mb": size_mb,
            "sha256": digest,
            "download_url": url,
        })
        print(f"PACKAGED {item['asset_name']} | {size_mb} MB | sha256={digest[:16]}...")

        if args.update_registry and mid in by_id:
            m = by_id[mid]
            m["download_mode"] = "direct_zip"
            m["download_url"] = url
            m["release_asset"] = item["asset_name"]
            m["sha256"] = digest
            m["size_mb"] = int(round(size_mb))
            m["expected_folder"] = folder
            m["expected_folders"] = [folder]
            m["license"] = item["license"]

    # Also fix us_busi_breast raw ONNX release_asset filename mismatch
    if args.update_registry and "us_busi_breast" in by_id:
        by_id["us_busi_breast"]["release_asset"] = "segmenter.onnx"

    if args.update_registry:
        reg["updated_at"] = datetime.now().strftime("%Y-%m-%d")
        models_p.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"UPDATED {models_p}")

    # Write clean Markdown release notes for GitHub Release `weights-v1.0`
    lines = [
        "# 3D MedSeg Hub — Adapted Public Model Weights (`weights-v1.0`)",
        "",
        "本 Release 托管已适配标准 **nnU-Net v2 目录结构** 与 **SHA-256 校验** 的公开医学影像分割权重包。",
        "**无需手动下载**：在 **3D MedSeg Hub** 桌面端中勾选对应模型并点击「开始分割」，软件会自动按需下载、校验 SHA-256 并原子解压到隔离权重目录。",
        "",
        "> **声明与协议合规**：以下所有权重均源自公开学术数据集/公开开源模型，**不含任何未公开/私有数据**；请严格遵守各上游模型的开源协议与引用要求（特别是 `CC-BY-NC-SA-4.0` 仅限非商业科研教学用途）。本软件仅供科研、教学与临床辅助参考，不作为独立临床诊断依据。",
        "",
        "| Model ID | Asset (`.segpkg.zip`) | Size | License | Upstream & Dataset | SHA-256 (first 16) |",
        "| :--- | :--- | ---: | :--- | :--- | :--- |",
    ]
    for r in results:
        lines.append(
            f"| `{r['model_id']}` | `{r['asset_name']}` | {r['size_mb']} MB | **{r['license']}** | {r['upstream']} | `{r['sha256'][:16]}...` |"
        )
    lines.append("")
    lines.append("其余 60+ 项公开模型（TotalSegmentator v3/v2、CADS 167、MONAI Model Zoo、MIC-DKFZ LIDC/MSD/NSCLC、超声 ONNX 等）由软件直接从官方上游仓库（GitHub / Zenodo / Hugging Face）按需自动拉取，详见仓库根目录 [`WEIGHTS_LICENSES.md`](https://github.com/sshuaichai/3D-MedSeg-Hub/blob/main/WEIGHTS_LICENSES.md)。")
    (out_dir / "WEIGHTS_RELEASE_NOTES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "weights_manifest.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
