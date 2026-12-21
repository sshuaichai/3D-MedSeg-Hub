"""
Settings & Docker-First Engine Management Dialog for 3D MedSeg Hub v2.1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


class DockerImageWorker(QThread):
    progress_changed = Signal(int, str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, action: str, engine_id: str, project_root: Path, app_config: Dict[str, Any]):
        super().__init__()
        self.action = action
        self.engine_id = engine_id
        self.project_root = project_root
        self.app_config = app_config

    def run(self) -> None:
        try:
            from docker_runner import build_engine_image, pull_engine_image

            cb = lambda p, m: self.progress_changed.emit(int(p), str(m))
            if self.action == "pull":
                img = pull_engine_image(self.engine_id, self.app_config, progress_cb=cb)
            else:
                img = build_engine_image(self.engine_id, self.project_root, self.app_config, progress_cb=cb)
            self.finished_ok.emit(img)
        except Exception as exc:
            self.failed.emit(str(exc))


class SettingsDialog(QDialog):
    """Configure Docker-first engine execution, image pull/build, GitHub sync, and dev overrides."""

    def __init__(self, project_root: Path, app_config: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.project_root = Path(project_root).resolve()
        self.app_config = app_config
        self.config_path = self.project_root / "config" / "app_config.json"
        self.img_worker: Optional[DockerImageWorker] = None
        self.engine_ids = ["totalsegmentator", "cads", "monai", "custom_nnunet"]

        self.setWindowTitle("系统设置与 Docker 引擎管理 — 3D MedSeg Hub v2.1")
        self.resize(840, 640)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        # Execution Mode Bar
        g_mode = QGroupBox("执行模式（临床发布默认 Docker 独立容器，零本地依赖）")
        hl_m = QHBoxLayout(g_mode)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Docker 独立容器模式（默认推荐，脱离本地 Conda/CUDA）", "docker")
        self.mode_combo.addItem("本地 Python 子进程模式（仅开发者本机调试）", "local_subprocess")
        cur_mode = str(self.app_config.get("execution_mode", "docker"))
        idx = self.mode_combo.findData(cur_mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        hl_m.addWidget(self.mode_combo, 1)
        root.addWidget(g_mode)

        tabs = QTabWidget()
        tabs.addTab(self._build_docker_tab(), "Docker 容器与镜像")
        tabs.addTab(self._build_general_tab(), "GitHub 与导出设置")
        tabs.addTab(self._build_dev_local_tab(), "开发者本地覆写")
        root.addWidget(tabs, 1)

        hb = QHBoxLayout()
        hb.addStretch()
        btn_save = QPushButton("保存设置")
        btn_save.setObjectName("PrimaryButton")
        btn_save.clicked.connect(self._save)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        hb.addWidget(btn_save)
        hb.addWidget(btn_cancel)
        root.addLayout(hb)

        self._refresh_docker_status()

    def _build_docker_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(8)

        self.lbl_docker_status = QLabel("正在检测 Docker 环境...")
        self.lbl_docker_status.setWordWrap(True)
        self.lbl_docker_status.setStyleSheet(
            "background-color: #0e131b; border: 1px solid #263145; border-radius: 6px; padding: 8px; color: #dbe4f3;"
        )
        lay.addWidget(self.lbl_docker_status)

        dcfg = self.app_config.get("docker") or {}
        opts = QHBoxLayout()
        self.chk_gpu = QCheckBox("启用 NVIDIA GPU 透传 (--gpus all)")
        self.chk_gpu.setChecked(bool(dcfg.get("use_gpu", True)))
        self.chk_auto_pull = QCheckBox("缺失镜像时自动 docker pull")
        self.chk_auto_pull.setChecked(bool(dcfg.get("auto_pull", True)))
        self.chk_cpu_fb = QCheckBox("GPU 不可用时容器内 CPU 重试")
        self.chk_cpu_fb.setChecked(bool(dcfg.get("cpu_fallback_in_container", True)))
        for c in (self.chk_gpu, self.chk_auto_pull, self.chk_cpu_fb):
            opts.addWidget(c)
        lay.addLayout(opts)

        f_reg = QFormLayout()
        self.edit_registry_prefix = QLineEdit(str(dcfg.get("registry_prefix", "")))
        self.edit_registry_prefix.setPlaceholderText("可选镜像仓库前缀，如 ghcr.io/<owner>")
        f_reg.addRow("Docker 镜像仓库前缀:", self.edit_registry_prefix)
        lay.addLayout(f_reg)

        self.docker_table = QTableWidget(len(self.engine_ids), 3)
        self.docker_table.setHorizontalHeaderLabels(["引擎", "镜像 Tag（可编辑）", "本地镜像状态"])
        self.docker_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.docker_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.docker_table.setSelectionMode(QTableWidget.SingleSelection)
        imgs = dcfg.get("images") or {}
        for r, eid in enumerate(self.engine_ids):
            it_e = QTableWidgetItem(eid)
            it_e.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.docker_table.setItem(r, 0, it_e)
            self.docker_table.setItem(r, 1, QTableWidgetItem(str(imgs.get(eid, ""))))
            it_s = QTableWidgetItem("待检测")
            it_s.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.docker_table.setItem(r, 2, it_s)
        lay.addWidget(self.docker_table, 1)

        self.docker_progress = QProgressBar()
        self.docker_progress.setRange(0, 100)
        self.lbl_docker_op = QLabel("提示：选中上方引擎行后可一键拉取或从 docker/Dockerfile.* 构建。")
        self.lbl_docker_op.setStyleSheet("color: #9bb0cb; font-size: 11.5px;")
        lay.addWidget(self.lbl_docker_op)
        lay.addWidget(self.docker_progress)

        btns = QHBoxLayout()
        b_det = QPushButton("重新检测 Docker")
        b_det.clicked.connect(self._refresh_docker_status)
        self.b_pull = QPushButton("拉取选中镜像")
        self.b_pull.setObjectName("PrimaryButton")
        self.b_pull.clicked.connect(lambda: self._run_image_op("pull"))
        self.b_build = QPushButton("本地构建选中镜像")
        self.b_build.clicked.connect(lambda: self._run_image_op("build"))
        btns.addWidget(b_det)
        btns.addWidget(self.b_pull)
        btns.addWidget(self.b_build)
        btns.addStretch()
        lay.addLayout(btns)
        return w

    def _build_general_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        g_gh = QGroupBox("GitHub 仓库与权重镜像设置")
        f_gh = QFormLayout(g_gh)
        self.edit_owner = QLineEdit(str(self.app_config.get("github_owner", "")))
        self.edit_repo = QLineEdit(str(self.app_config.get("github_repo", "")))
        self.edit_reg = QLineEdit(str(self.app_config.get("registry_url", "")))
        self.edit_reg.setPlaceholderText("留空则使用 raw.githubusercontent.com/<owner>/<repo>/main/registry/models.json")
        self.edit_mirror = QLineEdit(str(self.app_config.get("mirror_prefix", "")))
        self.edit_mirror.setPlaceholderText("可选加速前缀，如 https://ghfast.top/")
        f_gh.addRow("GitHub Owner:", self.edit_owner)
        f_gh.addRow("GitHub Repo:", self.edit_repo)
        f_gh.addRow("Registry URL:", self.edit_reg)
        f_gh.addRow("镜像加速前缀:", self.edit_mirror)
        lay.addWidget(g_gh)

        g_def = QGroupBox("默认自动导出选项")
        l_def = QVBoxLayout(g_def)
        defaults = self.app_config.get("defaults") or {}
        self.chk_auto_report = QCheckBox("分割完成后自动生成临床 HTML 报告 (含三平面与 3D 截图)")
        self.chk_auto_report.setChecked(bool(defaults.get("auto_generate_report", True)))
        self.chk_auto_mesh = QCheckBox("分割完成后自动导出 3D 表面网格 (STL / OBJ)")
        self.chk_auto_mesh.setChecked(bool(defaults.get("auto_export_meshes", False)))
        l_def.addWidget(self.chk_auto_report)
        l_def.addWidget(self.chk_auto_mesh)
        lay.addWidget(g_def)
        lay.addStretch()
        return w

    def _build_dev_local_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        note = QLabel("仅在上方切换为「本地 Python 子进程模式」进行开发调试时生效；临床发布版完全运行在 Docker 容器中。")
        note.setWordWrap(True)
        note.setStyleSheet("color: #fbbf24; font-size: 12px;")
        lay.addWidget(note)

        f_rt = QFormLayout()
        self.engine_edits: Dict[str, QLineEdit] = {}
        cur_rts = self.app_config.get("engine_runtimes") or {}
        for eid in self.engine_ids:
            h = QHBoxLayout()
            edit = QLineEdit(str(cur_rts.get(eid, "auto")))
            btn_browse = QPushButton("浏览...")
            btn_browse.clicked.connect(lambda _=False, e=edit: self._browse_python(e))
            h.addWidget(edit, 1)
            h.addWidget(btn_browse)
            f_rt.addRow(f"{eid}:", h)
            self.engine_edits[eid] = edit
        lay.addLayout(f_rt)
        lay.addStretch()
        return w

    def _refresh_docker_status(self) -> None:
        from docker_runner import detect_docker_environment

        info = detect_docker_environment(self.app_config)
        if not info["cli_installed"]:
            head = "Docker 状态：未安装 Docker CLI"
        elif not info["daemon_running"]:
            head = "Docker 状态：CLI 已安装，但 Daemon 未启动"
        else:
            head = f"Docker 状态：运行中 (v{info.get('server_version')}) | GPU: {'可用' if info['gpu_available'] else '不可用'}"
        self.lbl_docker_status.setText(f"{head}\n{info['guidance']}")

        imgs = info.get("images") or {}
        for r, eid in enumerate(self.engine_ids):
            st = imgs.get(eid) or {}
            installed = bool(st.get("installed"))
            item = QTableWidgetItem("已就绪" if installed else "未拉取/未构建")
            item.setForeground(QColor("#34d399" if installed else "#fbbf24"))
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.docker_table.setItem(r, 2, item)

    def _selected_docker_engine(self) -> Optional[str]:
        rows = self.docker_table.selectionModel().selectedRows()
        if not rows:
            return None
        it = self.docker_table.item(rows[0].row(), 0)
        return it.text() if it else None

    def _sync_docker_cfg_from_ui(self) -> None:
        dcfg = self.app_config.setdefault("docker", {})
        dcfg["registry_prefix"] = self.edit_registry_prefix.text().strip()
        dcfg["use_gpu"] = self.chk_gpu.isChecked()
        dcfg["auto_pull"] = self.chk_auto_pull.isChecked()
        dcfg["cpu_fallback_in_container"] = self.chk_cpu_fb.isChecked()
        imgs: Dict[str, str] = {}
        for r, eid in enumerate(self.engine_ids):
            it = self.docker_table.item(r, 1)
            imgs[eid] = it.text().strip() if it else ""
        dcfg["images"] = imgs

    def _run_image_op(self, action: str) -> None:
        eid = self._selected_docker_engine()
        if not eid:
            QMessageBox.information(self, "提示", "请先在镜像表格中选中一行引擎。")
            return
        if self.img_worker and self.img_worker.isRunning():
            return
        self._sync_docker_cfg_from_ui()
        self.b_pull.setEnabled(False)
        self.b_build.setEnabled(False)
        self.docker_progress.setValue(5)
        self.img_worker = DockerImageWorker(action, eid, self.project_root, self.app_config)
        self.img_worker.progress_changed.connect(lambda p, m: (self.docker_progress.setValue(p), self.lbl_docker_op.setText(m)))
        self.img_worker.finished_ok.connect(self._on_img_ok)
        self.img_worker.failed.connect(self._on_img_fail)
        self.img_worker.start()

    def _on_img_ok(self, img: str) -> None:
        self.b_pull.setEnabled(True)
        self.b_build.setEnabled(True)
        self.docker_progress.setValue(100)
        self.lbl_docker_op.setText(f"完成：{img}")
        self._refresh_docker_status()

    def _on_img_fail(self, err: str) -> None:
        self.b_pull.setEnabled(True)
        self.b_build.setEnabled(True)
        self.lbl_docker_op.setText(f"失败：{err[:120]}")
        QMessageBox.critical(self, "Docker 操作失败", err)

    def _browse_python(self, edit: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 Python 解释器", "", "Python (python.exe python);;所有文件 (*.*)")
        if path:
            edit.setText(path)

    def _save(self) -> None:
        self.app_config["execution_mode"] = self.mode_combo.currentData()
        self._sync_docker_cfg_from_ui()
        self.app_config["engine_runtimes"] = {k: e.text().strip() or "auto" for k, e in self.engine_edits.items()}
        self.app_config["github_owner"] = self.edit_owner.text().strip()
        self.app_config["github_repo"] = self.edit_repo.text().strip()
        self.app_config["registry_url"] = self.edit_reg.text().strip()
        self.app_config["mirror_prefix"] = self.edit_mirror.text().strip()
        self.app_config.setdefault("defaults", {})
        self.app_config["defaults"]["auto_generate_report"] = self.chk_auto_report.isChecked()
        self.app_config["defaults"]["auto_export_meshes"] = self.chk_auto_mesh.isChecked()
        self.config_path.write_text(json.dumps(self.app_config, ensure_ascii=False, indent=2), encoding="utf-8")
        self.accept()
