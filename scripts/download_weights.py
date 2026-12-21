"""
一键将公开分割模型权重下载到 SegTool/weights/ 隔离目录下，完全不改动原项目或其他文件夹。

示例：
  python scripts/download_weights.py --list
  python scripts/download_weights.py --list --engine monai
  python scripts/download_weights.py --models ts_total_fast cads_551 monai_spleen_ct
  python scripts/download_weights.py --all-cads --mirror https://ghfast.top/
  python scripts/download_weights.py --runtimes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from engines import CADSEngine, GenericNNUNetEngine, MONAIEngine, TotalSegmentatorEngine  # noqa: E402
from runtime_manager import detect_host_hardware, discover_python_runtimes, resolve_engine_python  # noqa: E402
from weight_manager import WeightManager  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="3D MedSeg Hub 隔离权重一键下载与环境检查工具")
    parser.add_argument("--list", action="store_true", help="列出已收录模型及本地安装状态")
    parser.add_argument("--engine", default="all", help="按引擎筛选 (totalsegmentator/cads/monai/custom_nnunet)")
    parser.add_argument("--models", nargs="+", help="指定要下载的模型 ID 列表")
    parser.add_argument("--all-cads", action="store_true", help="下载全部 CADS 551-559 模型权重")
    parser.add_argument("--all-monai", action="store_true", help="下载全部 MONAI 公开 Bundle 权重")
    parser.add_argument("--mirror", default="", help="可选 GitHub 加速前缀（如 https://ghfast.top/）")
    parser.add_argument("--runtimes", action="store_true", help="检测本机 GPU 与所有子项目 Python 运行环境")
    args = parser.parse_args()

    cfg = json.loads((PROJECT_ROOT / "config" / "app_config.json").read_text(encoding="utf-8"))

    if args.runtimes:
        hw = detect_host_hardware()
        print("Host Hardware:", json.dumps(hw, ensure_ascii=False, indent=2))
        rts = discover_python_runtimes(cfg, cache_path=PROJECT_ROOT / "cache" / "runtime_probe.json", force_refresh=True)
        for eid in ("totalsegmentator", "cads", "monai", "custom_nnunet"):
            info = resolve_engine_python(eid, app_config=cfg, runtimes=rts)
            print(f"  {eid:18s} -> {info['executable']} ({info['source']}, CUDA={info.get('cuda_available')})")
        return

    def _opt_src(rel: str | None) -> Path | None:
        s = (rel or "").strip()
        return (PROJECT_ROOT / s).resolve() if s else None

    engines = {
        "totalsegmentator": TotalSegmentatorEngine(
            PROJECT_ROOT / cfg["paths"]["totalsegmentator_weights"],
            _opt_src(cfg.get("external_codebases", {}).get("totalsegmentator_src")),
            PROJECT_ROOT,
        ),
        "cads": CADSEngine(
            PROJECT_ROOT / cfg["paths"]["cads_weights"],
            _opt_src(cfg.get("external_codebases", {}).get("cads_src")),
            PROJECT_ROOT,
        ),
        "monai": MONAIEngine(
            PROJECT_ROOT / cfg["paths"].get("monai_weights", "./weights/monai"),
            _opt_src(cfg.get("external_codebases", {}).get("monai_src")),
            PROJECT_ROOT,
        ),
        "custom_nnunet": GenericNNUNetEngine(
            PROJECT_ROOT / cfg["paths"]["custom_nnunet_weights"],
            project_root=PROJECT_ROOT,
        ),
    }
    wm = WeightManager(PROJECT_ROOT, cfg, engines)

    if args.list or (not args.models and not args.all_cads and not args.all_monai):
        print(f"权重隔离根目录: {(PROJECT_ROOT / cfg['paths']['weights_root']).resolve()}\n")
        for m in wm.list_models_with_status(subproject_filter=args.engine):
            flag = "[已安装]" if m["installed"] else "[未下载]"
            print(f"{flag:8s} {m['id']:24s} | {m['engine']:16s} | {m['modality']:5s} | {m['name']}")
        return

    targets = list(args.models or [])
    if args.all_cads:
        targets.extend([f"cads_{i}" for i in range(551, 560)])
    if args.all_monai:
        targets.extend(["monai_wholebody_ct", "monai_spleen_ct", "monai_vista3d"])

    for mid in dict.fromkeys(targets):
        print(f"\n>>> 开始拉取模型权重: {mid}")
        wm.download_model(mid, mirror_prefix=args.mirror, progress_cb=lambda p, msg: print(f"  [{p:3d}%] {msg}"))


if __name__ == "__main__":
    main()
