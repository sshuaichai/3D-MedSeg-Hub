from __future__ import annotations

import hashlib
import json
import os
import zipfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


ProgressCallback = Callable[[int, str], None]


@dataclass
class InferenceResult:
    engine: str
    task: str
    input_path: str
    output_dir: str
    primary_mask_path: Optional[str] = None
    mask_files: List[str] = field(default_factory=list)
    sub_masks: Dict[str, str] = field(default_factory=dict)
    label_map: Dict[int, Dict[str, str]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def safe_extract_zip(zip_path: Path, target_dir: Path) -> List[str]:
    """
    Validate all archive entries upfront (rejecting Zip-Slip, absolute paths,
    UNC paths, and cross-drive targets) then extract via a temporary staging
    directory so failures never leave half-installed weights.
    """
    import shutil
    import tempfile

    extracted: List[str] = []
    target_dir = Path(target_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    target_root = str(target_dir)

    with zipfile.ZipFile(zip_path, "r") as zf:
        members_to_extract: List[zipfile.ZipInfo] = []
        for info in zf.infolist():
            member = info.filename
            if not member or member.startswith("__MACOSX") or os.path.basename(member).startswith("._"):
                continue
            # Reject drive letters, UNC paths, leading slashes, and null bytes
            norm = member.replace("\\", "/")
            if "\x00" in member or norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
                raise ValueError(f"检测到不安全的压缩包路径 (Zip-Slip/绝对路径): {member}")
            dest = (target_dir / member).resolve()
            try:
                common = os.path.commonpath([target_root, str(dest)])
            except ValueError as exc:
                raise ValueError(f"检测到跨盘符压缩包路径 (Zip-Slip): {member}") from exc
            if common != target_root:
                raise ValueError(f"检测到不安全的压缩包路径 (Zip-Slip): {member}")
            members_to_extract.append(info)

        # Atomic staging extraction
        stage_dir = Path(tempfile.mkdtemp(prefix=".segpkg_stage_", dir=str(target_dir)))
        try:
            for info in members_to_extract:
                zf.extract(info, stage_dir)
                extracted.append(info.filename)

            for item in stage_dir.iterdir():
                dst = target_dir / item.name
                if item.is_dir():
                    shutil.copytree(item, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dst)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
    return extracted


def verify_file_sha256(file_path: Path, expected_sha256: Optional[str]) -> bool:
    if not expected_sha256:
        return True
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected_sha256.strip().lower()


class BaseSegEngine(ABC):
    """统一分割引擎插件基类。新增公开或自研模型只需继承此类并注册。"""

    engine_id: str = "base"
    subproject_name: str = "base"
    display_name: str = "Base Engine"

    def __init__(
        self,
        weights_dir: Path,
        source_dir: Optional[Path] = None,
        project_root: Optional[Path] = None,
    ):
        self.weights_dir = Path(weights_dir).resolve()
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.source_dir = Path(source_dir).resolve() if source_dir else None
        self.project_root = (
            Path(project_root).resolve()
            if project_root
            else Path(__file__).resolve().parent.parent.parent
        )

    def get_subproject_dir(self) -> Path:
        return self.project_root / "subprojects" / self.subproject_name

    def get_label_map(self, task: str) -> Dict[int, Dict[str, str]]:
        """Load bilingual label map ({int_id: {'key', 'en', 'zh'}}) from subprojects/<name>/label_map.json."""
        lm_path = self.get_subproject_dir() / "label_map.json"
        if not lm_path.exists():
            return {}
        try:
            with open(lm_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            tasks = data.get("tasks") or {}
            raw = tasks.get(str(task)) or {}
            if not raw and task == "all" and "global_labels" in data:
                raw = data["global_labels"]
            return {int(k): v for k, v in raw.items()}
        except Exception:
            return {}

    @abstractmethod
    def is_available(self) -> Dict[str, Any]:
        """检测该引擎代码库与核心依赖是否可用。"""

    @abstractmethod
    def check_model_installed(self, model_entry: Dict[str, Any]) -> bool:
        """检查指定模型权重是否已完整下载安装到 SegTool 隔离权重目录中。"""

    @abstractmethod
    def download_model(
        self,
        model_entry: Dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
    ) -> Path:
        """将模型权重下载到 SegTool 隔离权重目录。"""

    @abstractmethod
    def run_inference(
        self,
        input_path: Path,
        output_dir: Path,
        task: str,
        params: Optional[Dict[str, Any]] = None,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> InferenceResult:
        """执行分割推理并返回统一结果结构。"""
