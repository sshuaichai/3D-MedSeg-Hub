"""
Upgraded Model & Weight Center Dialog (Subproject tabs, VRAM warning, GitHub Releases check, offline .segpkg).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from workers import WeightDownloadWorker


class ModelHubDialog(QDialog):
    """原生桌面端「模型与权重中心」：按子项目浏览、显存校验、GitHub Releases 更新、离线 .segpkg 导入导出。"""

    def __init__(self, weight_manager, host_vram_gb: Optional[float] = None, parent=None):
        super().__init__(parent)
        self.weight_manager = weight_manager
        self.host_vram_gb = host_vram_gb
        self.all_models: List[Dict] = []
        self.current_subproject: str = "all"
        self.dl_worker: Optional[WeightDownloadWorker] = None

        self.setWindowTitle("模型与权重中心 — 3D MedSeg Hub（子项目隔离生态）")
        self.resize(1100, 660)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        # Header
        top = QHBoxLayout()
        vram_txt = f"本机 GPU 显存: {host_vram_gb:.1f} GB" if host_vram_gb else "未检测到独显 / CPU 模式"
        info = QLabel(
            f"隔离权重根目录：{self.weight_manager.weights_root}  |  {vram_txt}\n"
            "下载或离线导入后即可 100% 断网运行，绝不改动外部源码目录。"
        )
        info.setStyleSheet("color: #9bb0cb; font-size: 12px;")
        top.addWidget(info, 1)

        self.mirror_combo = QComboBox()
        reg = self.weight_manager.load_registry()
        for m in reg.get("mirrors", [{"name": "官方直连", "prefix": ""}]):
            self.mirror_combo.addItem(m["name"], m.get("prefix", ""))
        self.mirror_combo.setMinimumWidth(180)
        top.addWidget(self.mirror_combo)

        btn_sync = QPushButton("同步 GitHub 清单")
        btn_sync.clicked.connect(self._on_sync_github)
        btn_upd = QPushButton("检查 Release 更新")
        btn_upd.clicked.connect(self._on_check_updates)
        top.addWidget(btn_sync)
        top.addWidget(btn_upd)
        root.addLayout(top)

        # Subproject filter tabs
        self.tab_bar = QTabBar()
        self.subproject_keys = ["all", "totalsegmentator", "cads", "monai", "custom_nnunet"]
        for lbl in ["全部子项目", "TotalSegmentator v2", "CADS (167结构)", "MONAI / VISTA3D", "通用 nnU-Net v2"]:
            self.tab_bar.addTab(lbl)
        self.tab_bar.currentChanged.connect(self._on_tab_changed)
        root.addWidget(self.tab_bar)

        # Search + offline import bar
        bar = QHBoxLayout()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索模型名称、ID、模态 (CT/MR)、标签或 Task ID...")
        self.search_edit.textChanged.connect(self._apply_filter)
        bar.addWidget(self.search_edit, 1)

        self.offline_engine_combo = QComboBox()
        self.offline_engine_combo.addItem("自动识别 (segpkg 清单)", "")
        self.offline_engine_combo.addItem("TotalSegmentator", "totalsegmentator")
        self.offline_engine_combo.addItem("CADS (weights/cads)", "cads")
        self.offline_engine_combo.addItem("MONAI (weights/monai)", "monai")
        self.offline_engine_combo.addItem("通用 nnU-Net v2", "custom_nnunet")
        bar.addWidget(self.offline_engine_combo)

        btn_import = QPushButton("离线导入 (.segpkg/.zip)")
        btn_import.setObjectName("WarmButton")
        btn_import.clicked.connect(self._on_import_offline)
        bar.addWidget(btn_import)
        root.addLayout(bar)

        # Table
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            ["状态", "模型 ID", "名称", "子项目", "模态", "版本 / 协议", "结构数", "大小 / 显存"]
        )
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        root.addWidget(self.table, 1)

        self.lbl_status = QLabel("就绪：选中模型后可一键下载或打包离线 .segpkg.zip。")
        self.lbl_status.setStyleSheet("color: #a6bbd6; font-size: 12px;")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        root.addWidget(self.lbl_status)
        root.addWidget(self.progress)

        bottom = QHBoxLayout()
        self.btn_download = QPushButton("一键下载选中权重到本地")
        self.btn_download.setObjectName("PrimaryButton")
        self.btn_download.clicked.connect(self._on_download_selected)
        self.btn_export = QPushButton("打包为离线 .segpkg.zip")
        self.btn_export.clicked.connect(self._on_export_selected)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.accept)

        bottom.addWidget(self.btn_download)
        bottom.addWidget(self.btn_export)
        bottom.addStretch()
        bottom.addWidget(btn_close)
        root.addLayout(bottom)

        self.refresh_models()

    def _on_tab_changed(self, idx: int) -> None:
        self.current_subproject = self.subproject_keys[idx] if 0 <= idx < len(self.subproject_keys) else "all"
        self._apply_filter(self.search_edit.text())

    def refresh_models(self) -> None:
        self.all_models = self.weight_manager.list_models_with_status()
        self._apply_filter(self.search_edit.text())

    def _apply_filter(self, text: str) -> None:
        q = text.strip().lower()
        items = []
        for m in self.all_models:
            if self.current_subproject != "all":
                if m.get("subproject") != self.current_subproject and m.get("engine") != self.current_subproject:
                    continue
            if q:
                hay = " ".join(
                    [
                        str(m.get("name", "")),
                        str(m.get("id", "")),
                        str(m.get("engine", "")),
                        str(m.get("modality", "")),
                        str(m.get("description", "")),
                        " ".join(m.get("clinical_tags") or []),
                    ]
                ).lower()
                if q not in hay:
                    continue
            items.append(m)
        self._populate_table(items)

    def _populate_table(self, items: List[Dict]) -> None:
        self.table.setRowCount(len(items))
        for row, m in enumerate(items):
            installed = bool(m.get("installed"))
            st_item = QTableWidgetItem("已安装 · 可离线" if installed else "未下载")
            st_item.setForeground(QColor("#34d399" if installed else "#fbbf24"))
            st_item.setData(Qt.UserRole, m["id"])

            vram_req = float(m.get("vram_gb") or 0)
            vram_txt = f"{m.get('size_mb', '-')} MB / ≥{vram_req:g}GB"
            vram_item = QTableWidgetItem(vram_txt)
            if self.host_vram_gb and vram_req > self.host_vram_gb:
                vram_item.setForeground(QColor("#f87171"))
                vram_item.setToolTip(f"提示：本机显存 ({self.host_vram_gb:.1f} GB) 低于推荐值 ({vram_req:g} GB)")

            self.table.setItem(row, 0, st_item)
            self.table.setItem(row, 1, QTableWidgetItem(m["id"]))
            self.table.setItem(row, 2, QTableWidgetItem(m["name"]))
            self.table.setItem(row, 3, QTableWidgetItem(str(m.get("subproject", m["engine"]))))
            self.table.setItem(row, 4, QTableWidgetItem(str(m.get("modality", "CT"))))
            self.table.setItem(row, 5, QTableWidgetItem(f"{m.get('version', '-')} · {m.get('license', '')}"))
            self.table.setItem(row, 6, QTableWidgetItem(str(m.get("structures_count", "-"))))
            self.table.setItem(row, 7, vram_item)

        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)

    def _selected_model_id(self) -> Optional[str]:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.table.item(rows[0].row(), 0)
        return item.data(Qt.UserRole) if item else None

    def _on_download_selected(self) -> None:
        mid = self._selected_model_id()
        if not mid:
            QMessageBox.information(self, "提示", "请先选中一个模型。")
            return
        if self.dl_worker and self.dl_worker.isRunning():
            QMessageBox.warning(self, "下载中", "已有权重正在下载，请稍候。")
            return
        mirror = self.mirror_combo.currentData() or ""
        self.btn_download.setEnabled(False)
        self.progress.setValue(2)
        self.lbl_status.setText(f"开始下载权重 {mid}...")
        self.dl_worker = WeightDownloadWorker(self.weight_manager, mid, mirror_prefix=mirror)
        self.dl_worker.progress_changed.connect(self._on_dl_progress)
        self.dl_worker.finished_ok.connect(self._on_dl_ok)
        self.dl_worker.failed.connect(self._on_dl_fail)
        self.dl_worker.start()

    def _on_dl_progress(self, pct: int, msg: str) -> None:
        self.progress.setValue(pct)
        self.lbl_status.setText(msg)

    def _on_dl_ok(self, mid: str, out_dir: str) -> None:
        self.btn_download.setEnabled(True)
        self.progress.setValue(100)
        self.lbl_status.setText(f"完成：{mid} 已安装至 {out_dir}")
        self.refresh_models()
        QMessageBox.information(self, "安装成功", f"模型权重 {mid} 已安装到隔离目录：\n{out_dir}")

    def _on_dl_fail(self, mid: str, err: str) -> None:
        self.btn_download.setEnabled(True)
        self.lbl_status.setText(f"下载失败 ({mid}): {err}")
        QMessageBox.critical(self, "下载失败", f"模型 {mid} 下载失败：\n{err}")

    def _on_sync_github(self) -> None:
        try:
            data = self.weight_manager.sync_from_github()
            self.refresh_models()
            QMessageBox.information(self, "同步成功", f"已从 GitHub 更新清单，共 {len(data.get('models', []))} 个模型。")
        except Exception as exc:
            QMessageBox.warning(self, "同步提示", str(exc))

    def _on_check_updates(self) -> None:
        try:
            info = self.weight_manager.check_github_release_updates()
            msg = (
                f"当前版本：{info['current_version']}\n"
                f"最新 Release：{info['latest_tag']}\n"
                f"发布时间：{info.get('published_at')}\n"
                f"资产数量：{len(info.get('assets') or [])}"
            )
            if info.get("has_update"):
                msg += f"\n\n发现新版本！可前往：\n{info.get('html_url')}"
            else:
                msg += "\n\n当前已是最新版本。"
            QMessageBox.information(self, "GitHub Releases 检查", msg)
        except Exception as exc:
            QMessageBox.warning(self, "检查更新提示", str(exc))

    def _on_import_offline(self) -> None:
        zip_file, _ = QFileDialog.getOpenFileName(
            self, "选择离线权重包", "", "权重压缩包 (*.zip *.segpkg);;所有文件 (*.*)"
        )
        if not zip_file:
            return
        eng = self.offline_engine_combo.currentData() or None
        try:
            res = self.weight_manager.import_offline_package(Path(zip_file), eng)
            self.refresh_models()
            QMessageBox.information(
                self,
                "离线导入成功",
                f"目标引擎：{res['engine']}\n解压文件数：{res['files_extracted']}\n安装目录：{res['target_dir']}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "导入失败", str(exc))

    def _on_export_selected(self) -> None:
        mid = self._selected_model_id()
        if not mid:
            QMessageBox.information(self, "提示", "请先选中一个已安装的模型。")
            return
        try:
            out_zip = self.weight_manager.export_offline_package(mid)
            QMessageBox.information(self, "打包完成", f"已生成离线权重包与 SHA-256 校验文件：\n{out_zip}")
        except Exception as exc:
            QMessageBox.warning(self, "打包失败", str(exc))
