"""
GitHub Releases & Subproject Registry Tooling for 3D MedSeg Hub.

Usage:
  python scripts/release_tools.py --validate
  python scripts/release_tools.py --package-weight ts_total_fast
  python scripts/release_tools.py --generate-release-manifest --repo owner/repo --tag v2.0.0
  python scripts/release_tools.py --publish-release --repo owner/repo --tag v2.0.0 --assets dist/3D_MedSeg_Hub.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from engines import CADSEngine, GenericNNUNetEngine, MONAIEngine, TotalSegmentatorEngine, UltrasoundONNXEngine  # noqa: E402
from weight_manager import WeightManager  # noqa: E402


def _build_wm() -> WeightManager:
    cfg = json.loads((PROJECT_ROOT / "config" / "app_config.json").read_text(encoding="utf-8"))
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
        "ultrasound_onnx": UltrasoundONNXEngine(
            PROJECT_ROOT / cfg["paths"].get("ultrasound_weights", "./weights/ultrasound"),
            project_root=PROJECT_ROOT,
        ),
    }
    return WeightManager(PROJECT_ROOT, cfg, engines)


def validate_ecosystem() -> List[str]:
    """Validate registry/models.json, registry/subprojects.json, and every subproject manifest/label_map/release."""
    errors: List[str] = []

    schema_p = PROJECT_ROOT / "registry" / "schema.json"
    models_p = PROJECT_ROOT / "registry" / "models.json"
    sub_idx_p = PROJECT_ROOT / "registry" / "subprojects.json"

    for p in (schema_p, models_p, sub_idx_p):
        if not p.exists():
            errors.append(f"Missing required registry file: {p}")
    if errors:
        return errors

    models_data = json.loads(models_p.read_text(encoding="utf-8"))
    sub_idx = json.loads(sub_idx_p.read_text(encoding="utf-8"))

    for req in ("schema_version", "updated_at", "hub_name", "models"):
        if req not in models_data:
            errors.append(f"registry/models.json missing required key: {req}")

    seen_ids = set()
    valid_engines = {"totalsegmentator", "cads", "monai", "custom_nnunet", "ultrasound_onnx"}
    for m in models_data.get("models", []):
        mid = m.get("id")
        if not mid:
            errors.append("Model entry missing 'id'")
            continue
        if mid in seen_ids:
            errors.append(f"Duplicate model id: {mid}")
        seen_ids.add(mid)
        for k in ("name", "engine", "subproject", "task", "modality", "version", "download_mode", "local_subdir"):
            if k not in m:
                errors.append(f"Model {mid} missing required key: {k}")
        if m.get("engine") not in valid_engines:
            errors.append(f"Model {mid} has unknown engine: {m.get('engine')}")

    # Validate subprojects
    for sp in sub_idx.get("subprojects", []):
        sp_id = sp.get("id")
        for key in ("manifest", "label_map", "release"):
            fp = PROJECT_ROOT / sp.get(key, "")
            if not fp.exists():
                errors.append(f"Subproject {sp_id} missing {key}: {fp}")
                continue
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"Invalid JSON in {fp}: {exc}")
                continue
            if key == "manifest":
                for mk in ("id", "name", "upstream_repo", "license", "engine_class", "tasks"):
                    if mk not in data:
                        errors.append(f"{fp.name} ({sp_id}) missing key: {mk}")
            elif key == "label_map":
                if "tasks" not in data or not isinstance(data["tasks"], dict):
                    errors.append(f"{fp.name} ({sp_id}) missing 'tasks' dict")
                else:
                    for tname, tmap in data["tasks"].items():
                        for lid, info in tmap.items():
                            if not isinstance(info, dict) or not info.get("en") or not info.get("zh"):
                                errors.append(f"{sp_id}/{tname} label {lid} missing bilingual en/zh")
            elif key == "release":
                if "release_tag" not in data or "weights_assets" not in data:
                    errors.append(f"{fp.name} ({sp_id}) missing release_tag or weights_assets")

    return errors


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_release_manifest(repo: str, tag: str, update_files: bool = False) -> Dict[str, Any]:
    """Generate GitHub Release asset URLs for all models with release_asset set."""
    models_p = PROJECT_ROOT / "registry" / "models.json"
    data = json.loads(models_p.read_text(encoding="utf-8"))
    base_url = f"https://github.com/{repo}/releases/download/{tag}"

    updated = []
    for m in data.get("models", []):
        asset = m.get("release_asset")
        if asset and not m.get("download_url"):
            candidate_url = f"{base_url}/{asset}"
            local_pkg = PROJECT_ROOT / "offline_packages" / asset
            info: Dict[str, Any] = {"model_id": m["id"], "asset": asset, "url": candidate_url}
            if local_pkg.exists():
                info["sha256"] = sha256_file(local_pkg)
                info["size_mb"] = round(local_pkg.stat().st_size / (1024**2), 2)
                if update_files:
                    m["sha256"] = info["sha256"]
                    m["size_mb"] = info["size_mb"]
            if update_files:
                m["download_url"] = candidate_url
            updated.append(info)

    if update_files:
        models_p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"repo": repo, "tag": tag, "assets": updated}


def main() -> int:
    parser = argparse.ArgumentParser(description="3D MedSeg Hub GitHub Release & Validation Tool")
    parser.add_argument("--validate", action="store_true", help="Validate registry and all subproject metadata")
    parser.add_argument("--package-weight", help="Package an installed model weight into .segpkg.zip + .sha256")
    parser.add_argument("--generate-release-manifest", action="store_true", help="Preview/update release URLs")
    parser.add_argument("--repo", default="", help="GitHub repo (owner/name)")
    parser.add_argument("--tag", default="v2.0.0", help="Release tag")
    parser.add_argument("--write", action="store_true", help="Write updated URLs/SHA256 back to registry/models.json")
    parser.add_argument("--publish-release", action="store_true", help="Run gh release create (dry-run unless --confirm)")
    parser.add_argument("--assets", nargs="*", default=[], help="Asset files to upload")
    parser.add_argument("--confirm", action="store_true", help="Actually invoke gh release create")
    args = parser.parse_args()

    if args.validate:
        errs = validate_ecosystem()
        if errs:
            print("VALIDATION FAILED:")
            for e in errs:
                print(f"  - {e}")
            return 1
        sub_idx = json.loads((PROJECT_ROOT / "registry" / "subprojects.json").read_text(encoding="utf-8"))
        n_sp = len(sub_idx.get("subprojects", []))
        print(f"VALIDATION PASSED: All registries and {n_sp} subprojects are valid.")
        return 0

    if args.package_weight:
        wm = _build_wm()
        out = wm.export_offline_package(args.package_weight)
        print(f"Packaged: {out}")
        print(f"SHA-256:  {sha256_file(out)}")
        return 0

    if args.generate_release_manifest:
        if not args.repo:
            print("Error: --repo owner/name is required", file=sys.stderr)
            return 2
        res = generate_release_manifest(args.repo, args.tag, update_files=args.write)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.publish_release:
        if not args.repo:
            print("Error: --repo owner/name is required", file=sys.stderr)
            return 2
        cmd = ["gh", "release", "create", args.tag, *args.assets, "--repo", args.repo, "--title", f"3D MedSeg Hub {args.tag}", "--generate-notes"]
        if not args.confirm:
            print("DRY RUN (pass --confirm to execute):")
            print(" ", " ".join(cmd))
            return 0
        subprocess.run(cmd, check=True)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
