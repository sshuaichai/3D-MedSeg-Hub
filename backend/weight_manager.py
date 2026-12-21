from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from download_utils import DownloadCancelledError, download_file_atomic, is_forbidden_model
from engines.base import BaseSegEngine, ProgressCallback, safe_extract_zip, verify_file_sha256


class SyncConfigError(ValueError):
    """Raised when remote GitHub registry sync is requested before configuring registry_url or github_owner/repo."""


class WeightManager:
    """统一权重与子项目注册中心：GitHub Releases 同步、校验下载、离线 .segpkg 导入导出与隔离管理。"""

    def __init__(
        self,
        project_root: Path,
        config: Dict[str, Any],
        engines: Dict[str, BaseSegEngine],
        data_root: Optional[Path] = None,
    ):
        self.project_root = Path(project_root).resolve()
        self.data_root = Path(data_root).resolve() if data_root else self.project_root
        self.config = config
        self.engines = engines
        self.bundled_registry_path = self.project_root / "registry" / "models.json"
        self.local_registry_path = self.data_root / "registry" / "models.json"
        self.subprojects_index_path = self.project_root / "registry" / "subprojects.json"
        self.weights_root = (self.data_root / config["paths"]["weights_root"]).resolve()
        self.offline_root = (self.data_root / config["paths"]["offline_packages_root"]).resolve()
        self.weights_root.mkdir(parents=True, exist_ok=True)
        self.offline_root.mkdir(parents=True, exist_ok=True)

    def load_registry(self) -> Dict[str, Any]:
        reg_p = self.local_registry_path if self.local_registry_path.is_file() else self.bundled_registry_path
        with open(reg_p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data.get("models"), list):
            data["models"] = [m for m in data["models"] if not is_forbidden_model(m)]
        return data

    def load_subprojects(self) -> List[Dict[str, Any]]:
        """Load all subproject manifest.json entries declared under subprojects/."""
        items: List[Dict[str, Any]] = []
        if self.subprojects_index_path.exists():
            idx = json.loads(self.subprojects_index_path.read_text(encoding="utf-8"))
            for sp in idx.get("subprojects", []):
                mp = self.project_root / sp["manifest"]
                if mp.exists():
                    data = json.loads(mp.read_text(encoding="utf-8"))
                    data["engine_id"] = sp.get("engine_id", data.get("id"))
                    data["label_map_path"] = str((self.project_root / sp["label_map"]).resolve())
                    data["release_path"] = str((self.project_root / sp["release"]).resolve())
                    items.append(data)
            return items

        sp_root = self.project_root / "subprojects"
        if sp_root.exists():
            for mf in sorted(sp_root.glob("*/manifest.json")):
                items.append(json.loads(mf.read_text(encoding="utf-8")))
        return items

    def _resolve_registry_url(self, custom_registry_url: Optional[str] = None) -> str:
        url = (custom_registry_url or self.config.get("registry_url") or "").strip()
        if url:
            return url
        owner = (self.config.get("github_owner") or "").strip()
        repo = (self.config.get("github_repo") or "").strip()
        if owner and repo:
            return f"https://raw.githubusercontent.com/{owner}/{repo}/main/registry/models.json"
        return ""

    def sync_from_github(self, custom_registry_url: Optional[str] = None) -> Dict[str, Any]:
        """从 GitHub 仓库拉取最新 models.json 并更新本地注册表缓存。"""
        url = self._resolve_registry_url(custom_registry_url)
        if not url:
            raise SyncConfigError(
                "尚未配置远程清单地址：请在「Docker 与快捷方式 / 系统设置」中填写「远程模型清单 URL」或 GitHub 仓库后再同步。"
            )

        mirror = (self.config.get("mirror_prefix") or "").strip()
        final_url = f"{mirror}{url}" if mirror and url.startswith("https://") else url

        resp = requests.get(final_url, timeout=30, headers={"User-Agent": "3D-MedSeg-Hub/3.0"})
        resp.raise_for_status()
        data = resp.json()
        if "models" not in data or not isinstance(data["models"], list):
            raise ValueError("远程清单格式无效：缺少 models 数组。")
        data["models"] = [m for m in data["models"] if not is_forbidden_model(m)]

        self.local_registry_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_reg = self.local_registry_path.with_suffix(".json.tmp")
        tmp_reg.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_reg, self.local_registry_path)
        return data

    def check_github_release_updates(self) -> Dict[str, Any]:
        """Query GitHub Releases API for newer app versions & available weight assets."""
        owner = (self.config.get("github_owner") or "").strip()
        repo = (self.config.get("github_repo") or "").strip()
        if not owner or not repo:
            raise ValueError("尚未在 config/app_config.json 中配置 github_owner 与 github_repo。")

        api_url = f"https://api.github.com/repos/{owner}/{repo}/releases/latest"
        resp = requests.get(api_url, timeout=20, headers={"Accept": "application/vnd.github+json"})
        resp.raise_for_status()
        rel = resp.json()
        latest_tag = str(rel.get("tag_name", "")).lstrip("v")
        current_ver = str(self.config.get("version", "0.0.0")).lstrip("v")
        assets = [
            {"name": a.get("name"), "size_mb": round((a.get("size", 0) or 0) / (1024**2), 1), "url": a.get("browser_download_url")}
            for a in rel.get("assets", [])
        ]
        return {
            "latest_tag": rel.get("tag_name"),
            "current_version": self.config.get("version"),
            "has_update": bool(latest_tag and latest_tag != current_ver),
            "html_url": rel.get("html_url"),
            "published_at": rel.get("published_at"),
            "assets": assets,
        }

    def list_models_with_status(self, subproject_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        reg = self.load_registry()
        result: List[Dict[str, Any]] = []
        for entry in reg.get("models", []):
            if subproject_filter and subproject_filter != "all":
                if entry.get("subproject") != subproject_filter and entry.get("engine") != subproject_filter:
                    continue
            engine = self.engines.get(entry.get("engine"))
            installed = bool(engine and engine.check_model_installed(entry))
            item = dict(entry)
            item["installed"] = installed
            item["local_weights_dir"] = str(engine.weights_dir) if engine else str(self.weights_root)
            result.append(item)
        return result

    _LEGACY_MODEL_ALIASES: Dict[str, str] = {
        "ts_total_v3": "ts_total",
        "ts_total_fast": "ts_total",
        "ts_total_fastest": "ts_total",
        "ts_total_v3_fast": "ts_total",
        "ts_total_mr_fast": "ts_total_mr",
        "ts_body_6mm": "ts_body",
    }

    def get_model_entry(self, model_id: str) -> Dict[str, Any]:
        reg = self.load_registry()
        target_id = self._LEGACY_MODEL_ALIASES.get(model_id, model_id)
        for entry in reg.get("models", []):
            if entry["id"] == target_id or entry["id"] == model_id:
                return entry
        raise KeyError(f"未找到模型 ID: {model_id}")

    def download_model(
        self,
        model_id: str,
        mirror_prefix: str = "",
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[Any] = None,
    ) -> Path:
        entry = self.get_model_entry(model_id)
        if is_forbidden_model(entry):
            raise ValueError(f"模型 {model_id} 属于已排除的未公开数据集，禁止下载或运行。")
        engine_id = entry["engine"]
        engine = self.engines.get(engine_id)
        if not engine:
            raise ValueError(f"不支持的分割引擎: {engine_id}")

        eff_mirror = (mirror_prefix or self.config.get("mirror_prefix") or "").strip()
        mode = entry.get("download_mode", "direct_zip")
        if mode == "totalseg_builtin":
            if str(self.config.get("execution_mode", "docker")).lower() == "docker":
                try:
                    from docker_runner import DockerEngineRunner, detect_docker_environment

                    dk = detect_docker_environment(self.config)
                    if dk.get("daemon_running"):
                        runner = DockerEngineRunner(self.project_root, self.config)
                        res = runner.run_job(
                            payload={
                                "action": "download",
                                "engine": engine_id,
                                "weights_dir": str(engine.weights_dir),
                                "model_entry": entry,
                                "mirror_prefix": eff_mirror,
                            },
                            progress_cb=progress_cb,
                        )
                        return Path(res.get("output_dir") or engine.weights_dir)
                except Exception:
                    pass
            return engine.download_model(entry, progress_cb=progress_cb, mirror_prefix=eff_mirror, cancel_check=cancel_check)

        if (engine_id in ("cads", "monai", "ultrasound_onnx") and mode in ("direct_zip", "monai_bundle")) or (
            engine_id == "custom_nnunet" and mode == "hf_nnunet"
        ):
            return engine.download_model(entry, progress_cb=progress_cb, mirror_prefix=eff_mirror, cancel_check=cancel_check)

        url = entry.get("download_url")
        if not url:
            raise ValueError(f"模型 {model_id} 暂无官方直连下载地址（社区槽位），请使用「离线导入 .segpkg/.zip」。")
        url_clean = url.split("?")[0].lower()
        # Handle raw checkpoint files (.pth/.pt/.onnx/.safetensors) atomically without zip extraction
        if url_clean.endswith((".pth", ".pt", ".onnx", ".safetensors", ".ckpt")):
            sub = entry.get("expected_folder") or model_id
            base_root = (self.weights_root / entry.get("local_subdir", engine_id)).resolve()
            out_dir = base_root / sub
            out_dir.mkdir(parents=True, exist_ok=True)
            url_fname = Path(url_clean).name
            url_ext = Path(url_clean).suffix.lower()
            asset_cand = str(entry.get("release_asset") or "").strip()
            # Never save a raw .onnx/.pth checkpoint under a .zip filename!
            fname = asset_cand if (asset_cand and Path(asset_cand).suffix.lower() == url_ext) else url_fname
            dst = out_dir / fname
            download_file_atomic(
                url,
                dst,
                mirror_prefix=eff_mirror,
                sha256=entry.get("sha256"),
                progress_cb=progress_cb,
                cancel_check=cancel_check,
                pct_start=5,
                pct_end=96,
                timeout=180,
                label=fname,
            )
            if progress_cb:
                progress_cb(100, f"模型 {model_id} 已安装至 {dst.name}")
            return dst

        target_dir = engine.weights_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp_zip = target_dir / f".tmp_{model_id}_{os.getpid()}.zip"
        stage_dir = target_dir / f".stage_{model_id}_{os.getpid()}"
        try:
            download_file_atomic(
                url,
                tmp_zip,
                mirror_prefix=eff_mirror,
                sha256=entry.get("sha256"),
                progress_cb=progress_cb,
                cancel_check=cancel_check,
                pct_start=5,
                pct_end=84,
                timeout=300,
                label=model_id,
            )
            if progress_cb:
                progress_cb(88, "正在校验并安全解压权重到隔离暂存区...")
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            stage_dir.mkdir(parents=True, exist_ok=True)
            safe_extract_zip(tmp_zip, stage_dir)

            # Validate optional segpkg_manifest.json before stripping it
            manifest_p = stage_dir / "segpkg_manifest.json"
            if manifest_p.is_file():
                try:
                    mf = json.loads(manifest_p.read_text(encoding="utf-8"))
                    mf_eng = str(mf.get("engine") or "").strip()
                    if mf_eng and mf_eng != engine_id:
                        raise ValueError(f"权重包引擎不匹配: 期望 {engine_id}，实际 {mf_eng}")
                finally:
                    manifest_p.unlink(missing_ok=True)

            # Atomic promotion from staging into target_dir (prevents partial/corrupt install on failure)
            expected_folders = list(entry.get("expected_folders") or [])
            if not expected_folders and entry.get("expected_folder"):
                expected_folders = [str(entry["expected_folder"])]
            if expected_folders:
                missing_ef = [ef for ef in expected_folders if not (stage_dir / ef).exists()]
                if missing_ef:
                    # Handle single-folder archive without wrapper if only one folder expected
                    stage_children = [c for c in stage_dir.iterdir() if c.name != "__MACOSX"]
                    if len(expected_folders) == 1 and stage_children and not (stage_dir / expected_folders[0]).exists():
                        wrapped = stage_dir / expected_folders[0]
                        wrapped.mkdir(parents=True, exist_ok=True)
                        for ch in stage_children:
                            shutil.move(str(ch), str(wrapped / ch.name))
                    else:
                        raise ValueError(f"权重压缩包缺少预期目录: {missing_ef}")

            if progress_cb:
                progress_cb(94, "正在原子提交权重到 3D MedSeg Hub 隔离目录...")
            for child in list(stage_dir.iterdir()):
                if child.name == "__MACOSX":
                    continue
                dest = target_dir / child.name
                if dest.exists():
                    if dest.is_dir():
                        shutil.rmtree(dest)
                    else:
                        dest.unlink()
                shutil.move(str(child), str(dest))

            if progress_cb:
                progress_cb(100, f"模型 {model_id} 已校验安装至本地，可离线推理。")
            return target_dir
        finally:
            if tmp_zip.exists():
                tmp_zip.unlink(missing_ok=True)
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    def import_offline_package(self, zip_path: Path, engine_id: Optional[str] = None) -> Dict[str, Any]:
        """医院内网断网环境：导入 .segpkg / .zip 权重包（若含 segpkg_manifest.json 可自动识别目标引擎）。"""
        zip_path = Path(zip_path).resolve()
        if not zip_path.exists():
            raise FileNotFoundError(f"离线权重包不存在: {zip_path}")

        manifest_data: Optional[Dict[str, Any]] = None
        with zipfile.ZipFile(zip_path, "r") as zf:
            if "segpkg_manifest.json" in zf.namelist():
                try:
                    manifest_data = json.loads(zf.read("segpkg_manifest.json").decode("utf-8"))
                except Exception:
                    manifest_data = None

        resolved_engine_id = engine_id or (manifest_data or {}).get("engine")
        if not resolved_engine_id:
            raise ValueError("未指定目标引擎且压缩包不含 segpkg_manifest.json。")
        engine = self.engines.get(resolved_engine_id)
        if not engine:
            raise ValueError(f"未知的引擎类型: {resolved_engine_id}")

        extracted = safe_extract_zip(zip_path, engine.weights_dir)
        # Clean manifest marker out of weights directory if extracted
        marker = engine.weights_dir / "segpkg_manifest.json"
        if marker.exists():
            marker.unlink()

        return {
            "engine": resolved_engine_id,
            "model_id": (manifest_data or {}).get("model_id"),
            "target_dir": str(engine.weights_dir),
            "files_extracted": len([m for m in extracted if m != "segpkg_manifest.json"]),
            "manifest": manifest_data,
        }

    def export_offline_package(self, model_id: str, out_path: Optional[Path] = None) -> Path:
        """将已安装的本地权重打包成带 segpkg_manifest.json 与 SHA-256 的离线 .segpkg.zip。"""
        entry = self.get_model_entry(model_id)
        engine = self.engines[entry["engine"]]

        folders = list(entry.get("expected_folders") or [])
        if not folders and entry.get("expected_folder"):
            folders = [entry["expected_folder"]]
        if not folders:
            raise ValueError("该模型未声明 expected_folder(s)，无法自动打包。")

        src_dirs: List[Path] = []
        for fn in folders:
            sd = engine.weights_dir / fn
            if not sd.exists():
                raise FileNotFoundError(f"本地尚未安装完整权重目录: {sd}")
            src_dirs.append(sd)

        out_zip = (
            Path(out_path).resolve()
            if out_path
            else self.offline_root / f"{model_id}_{entry.get('version', '1.0')}.segpkg.zip"
        )
        out_zip.parent.mkdir(parents=True, exist_ok=True)

        manifest = {
            "schema_version": "2.0",
            "model_id": model_id,
            "name": entry.get("name"),
            "engine": entry["engine"],
            "subproject": entry.get("subproject", entry["engine"]),
            "version": entry.get("version", "1.0.0"),
            "license": entry.get("license", ""),
            "expected_folders": folders,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("segpkg_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            for sd in src_dirs:
                for file_path in sd.rglob("*"):
                    if file_path.is_file():
                        zf.write(file_path, arcname=file_path.relative_to(engine.weights_dir))

        # Write sidecar .sha256 for GitHub Releases verification
        sha = hashlib.sha256()
        with open(out_zip, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(chunk)
        sha_hex = sha.hexdigest()
        sidecar = out_zip.with_suffix(out_zip.suffix + ".sha256")
        sidecar.write_text(f"{sha_hex}  {out_zip.name}\n", encoding="utf-8")
        return out_zip

    @staticmethod
    def _safe_extract_zip(zip_path: Path, target_dir: Path) -> List[str]:
        return safe_extract_zip(zip_path, target_dir)
