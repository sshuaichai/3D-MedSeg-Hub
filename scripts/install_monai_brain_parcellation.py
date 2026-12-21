"""
Download and install the official open-source MONAI Whole-Brain MRI Parcellation
Bundle (`MONAI/wholeBrainSeg_Large_UNEST_segmentation` v0.2.8, Apache-2.0, 133 brain
anatomical structures) into `weights/monai/wholeBrainSeg_Large_UNEST_segmentation/`,
register all 133 bilingual brain labels in `subprojects/monai/label_map.json`, and
register `monai_whole_brain_mri` in `registry/models.json`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from download_utils import download_file_atomic

BUNDLE_NAME = "wholeBrainSeg_Large_UNEST_segmentation"
HF_REPO = f"MONAI/{BUNDLE_NAME}"
DST_DIR = ROOT / "weights" / "monai" / BUNDLE_NAME

# Authoritative neuroanatomical Chinese glossary for automated bilingual mapping of all 133 regions
_EXACT_ZH: Dict[str, str] = {
    "3rd-Ventricle": "第三脑室",
    "4th-Ventricle": "第四脑室",
    "Brain-Stem": "脑干",
    "CSF": "脑脊液 (CSF)",
    "Optic-Chiasm": "视交叉",
    "Cerebellar-Vermal-Lobules-I-V": "小脑蚓部 I–V 叶",
    "Cerebellar-Vermal-Lobules-VI-VII": "小脑蚓部 VI–VII 叶",
    "Cerebellar-Vermal-Lobules-VIII-X": "小脑蚓部 VIII–X 叶",
}

_TERM_MAP = [
    ("Accumbens-Area", "伏隔核"),
    ("Amygdala", "杏仁核"),
    ("Caudate", "尾状核"),
    ("Cerebellum-Exterior", "小脑皮质"),
    ("Cerebellum-White-Matter", "小脑白质"),
    ("Cerebral-White-Matter", "大脑白质"),
    ("Hippocampus", "海马"),
    ("Inf-Lat-Vent", "侧脑室下角"),
    ("Lateral-Ventricle", "侧脑室"),
    ("Pallidum", "苍白球"),
    ("Putamen", "壳核"),
    ("Thalamus-Proper", "丘脑"),
    ("Ventral-DC", "腹侧间脑"),
    ("Basal-Forebrain", "基底前脑"),
    ("vessel", "脑血管"),
    ("ACgG", "前扣带回"),
    ("AIns", "前岛叶"),
    ("AOrG", "前眶回"),
    ("AnG", "角回"),
    ("Calc", "距状裂皮质"),
    ("CO", "中央岛盖"),
    ("Cun", "楔叶"),
    ("Ent", "内嗅皮质"),
    ("FO", "额叶岛盖"),
    ("FRP", "额极"),
    ("FuG", "梭状回"),
    ("GRe", "直回"),
    ("IOG", "枕下回"),
    ("ITG", "颞下回"),
    ("LiG", "舌回"),
    ("LOrG", "外侧眶回"),
    ("MCgG", "中扣带回"),
    ("MFC", "内侧额叶皮质"),
    ("MFG", "额中回"),
    ("MOG", "枕中回"),
    ("MOrG", "内侧眶回"),
    ("MPoG", "中央后回内侧部"),
    ("MPrG", "中央前回内侧部"),
    ("MSFG", "额上回内侧部"),
    ("MTG", "颞中回"),
    ("OCP", "枕极"),
    ("OFuG", "枕梭状回"),
    ("OpIFG", "额下回岛盖部"),
    ("OrIFG", "额下回眶部"),
    ("PCgG", "后扣带回"),
    ("PCu", "楔前叶"),
    ("PHG", "海马旁回"),
    ("PIns", "后岛叶"),
    ("PO", "顶叶岛盖"),
    ("PoG", "中央后回"),
    ("POrG", "后眶回"),
    ("PP", "颞极平面"),
    ("PrG", "中央前回"),
    ("PT", "颞平面"),
    ("SCA", "胼胝体下区"),
    ("SFG", "额上回"),
    ("SMC", "辅助运动皮质"),
    ("SMG", "缘上回"),
    ("SOG", "枕上回"),
    ("SPL", "顶上小叶"),
    ("STG", "颞上回"),
    ("TMP", "颞极"),
    ("TrIFG", "额下回三角部"),
    ("TTG", "颞横回"),
]


def _translate_brain_label(en_name: str) -> str:
    if en_name in _EXACT_ZH:
        return _EXACT_ZH[en_name]
    side = ""
    rest = en_name
    if rest.startswith("Right-"):
        side = "右侧"
        rest = rest[len("Right-"):]
    elif rest.startswith("Left-"):
        side = "左侧"
        rest = rest[len("Left-"):]
    elif rest.startswith("Right "):
        side = "右侧"
        rest = rest[len("Right "):]
    elif rest.startswith("Left "):
        side = "左侧"
        rest = rest[len("Left "):]
    for code, zh in _TERM_MAP:
        if rest == code or rest.startswith(code + " ") or rest.startswith(code + "-"):
            return f"{side}{zh}"
    return f"{side}{rest}" if side else en_name


def _fetch_hf_tree() -> list[dict]:
    urls = [
        f"https://huggingface.co/api/models/{HF_REPO}/tree/main?recursive=true",
        f"https://hf-mirror.com/api/models/{HF_REPO}/tree/main?recursive=true",
    ]
    last_err = None
    for u in urls:
        try:
            r = requests.get(u, timeout=25, headers={"User-Agent": "3D-MedSeg-Hub/3.0"})
            r.raise_for_status()
            return [x for x in r.json() if x.get("type") == "file"]
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to list HF repo {HF_REPO}: {last_err}")


def main() -> int:
    print(f"Listing files in HuggingFace {HF_REPO}...", flush=True)
    files = _fetch_hf_tree()
    keep_prefixes = ("configs/", "models/", "scripts/", "LICENSE")
    to_dl = [
        f for f in files
        if any(f["path"].startswith(p) for p in keep_prefixes)
        and not f["path"].endswith((".md", ".png", ".jpg"))
    ]
    print(f"Downloading {len(to_dl)} bundle files into {DST_DIR}...", flush=True)
    for item in to_dl:
        rel = item["path"]
        dst = DST_DIR / rel
        size_mb = (item.get("size") or 0) / 1e6
        if dst.exists() and dst.stat().st_size >= max(100, int((item.get("size") or 0) * 0.99)):
            print(f"  SKIP existing {rel} ({size_mb:.2f} MB)", flush=True)
            continue
        url = f"https://huggingface.co/{HF_REPO}/resolve/main/{rel}"
        print(f"  DL {rel} ({size_mb:.2f} MB)...", flush=True)
        download_file_atomic(
            url,
            dst,
            timeout=240,
            label=rel,
            progress_cb=(lambda p, m: print(f"    {p}% {m}", flush=True)) if size_mb > 10 else None,
        )

    # Parse 133 official labels from configs/metadata.json
    meta_p = DST_DIR / "configs" / "metadata.json"
    md = json.loads(meta_p.read_text(encoding="utf-8"))
    ch_def = md["network_data_format"]["outputs"]["pred"]["channel_def"]
    label_entries: Dict[str, Dict[str, str]] = {}
    for k_str, en_raw in sorted(ch_def.items(), key=lambda kv: int(kv[0])):
        lid = int(k_str)
        if lid <= 0:
            continue
        en_clean = str(en_raw).strip()
        key_slug = re.sub(r"[^a-z0-9]+", "_", en_clean.lower()).strip("_")
        label_entries[str(lid)] = {
            "key": key_slug,
            "en": en_clean,
            "zh": _translate_brain_label(en_clean),
        }
    print(f"Parsed {len(label_entries)} official brain parcellation structures!", flush=True)

    # Update subprojects/monai/label_map.json
    lm_p = ROOT / "subprojects" / "monai" / "label_map.json"
    lm_data = json.loads(lm_p.read_text(encoding="utf-8"))
    lm_data.setdefault("tasks", {})[BUNDLE_NAME] = label_entries
    lm_p.write_text(json.dumps(lm_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated {lm_p} with task={BUNDLE_NAME} ({len(label_entries)} labels)", flush=True)

    # Register monai_whole_brain_mri in registry/models.json
    reg_p = ROOT / "registry" / "models.json"
    reg = json.loads(reg_p.read_text(encoding="utf-8"))
    new_entry = {
        "id": "monai_whole_brain_mri",
        "name": "MONAI 全脑 MRI 133 结构解剖分区 (UNEST)",
        "engine": "monai",
        "subproject": "monai",
        "category": "brain_spine",
        "modality": "MR",
        "task": BUNDLE_NAME,
        "expected_folder": BUNDLE_NAME,
        "structures_count": len(label_entries),
        "vram_gb": 6,
        "recommended_vram_gb": 8,
        "license": "Apache-2.0",
        "download_mode": "monai_bundle",
        "download_url": f"https://huggingface.co/{HF_REPO}/resolve/main/models/model.pt",
        "hf_bundle_repo": HF_REPO,
        "description": "MONAI 官方开源 T1 脑部 MRI 全脑精细解剖分区模型（UNEST 架构），可自动分割 132 个皮层脑回、海马、杏仁核、丘脑、基底节、脑干、小脑与脑室系统。",
        "clinical_tags": ["脑部分区", "海马", "杏仁核", "丘脑", "皮层脑回", "基底节", "小脑", "脑室", "MRI"],
        "training_data": "45 例 Mindboggle/OASIS Multi-Atlas T1 加权脑部 MRI（133 类 BrainCOLOR 标注）",
        "validation_data": "5 例独立 T1 MRI 留出测试集 + Multi-Atlas 外部验证",
        "metrics": "133 类全脑分区平均 Dice ≈ 0.745（海马/丘脑/脑干/侧脑室 > 0.85）",
    }
    models = reg["models"]
    idx_existing = next((i for i, m in enumerate(models) if m.get("id") == "monai_whole_brain_mri"), None)
    if idx_existing is not None:
        models[idx_existing] = new_entry
    else:
        # Insert right after monai_brats_mri so brain MRI models sit together
        brats_i = next((i for i, m in enumerate(models) if m.get("id") == "monai_brats_mri"), len(models) - 1)
        models.insert(brats_i + 1, new_entry)
    reg_p.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Registered monai_whole_brain_mri in {reg_p} (total models={len(models)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
