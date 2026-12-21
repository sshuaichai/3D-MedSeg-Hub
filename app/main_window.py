from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from model_hub_dialog import ModelHubDialog
from settings_dialog import SettingsDialog
from shortcut_dialog import ShortcutSyncDialog
from viewer_widget import MPRViewerWidget
from workers import BatchSegmentationWorker, MeshExportWorker, SegmentationWorker


def svg_to_qicon(svg_path: Path, size: int = 128) -> QIcon:
    if not svg_path.exists():
        return QIcon()
    renderer = QSvgRenderer(str(svg_path))
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    renderer.render(painter)
    painter.end()
    return QIcon(pix)


class DicomSeriesDialog(QDialog):
    """Picker shown when a DICOM folder contains more than one series."""

    def __init__(self, series_list: List[Dict[str, Any]], parent=None):
        super().__init__(parent)
        self.setWindowTitle("检测到多个 DICOM 序列 — 请选择主序列")
        self.resize(620, 320)
        self.selected_uid: Optional[str] = series_list[0]["series_uid"] if series_list else None

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("该目录包含多个 DICOM 序列，请选择需要分割与分析的目标序列："))
        self.list_w = QListWidget()
        for s in series_list:
            txt = (
                f"[{s.get('modality', '?')}] {s.get('series_description', '')} | "
                f"{s.get('num_slices', 0)} 层 | 患者: {s.get('patient_id') or '-'} | "
                f"层厚: {s.get('slice_thickness') or '-'}"
            )
            item = QListWidgetItem(txt)
            item.setData(Qt.UserRole, s["series_uid"])
            self.list_w.addItem(item)
        if series_list:
            self.list_w.setCurrentRow(0)
        lay.addWidget(self.list_w, 1)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self._accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def _accept(self) -> None:
        item = self.list_w.currentItem()
        if item:
            self.selected_uid = item.data(Qt.UserRole)
        self.accept()


class MedSegMainWindow(QMainWindow):
    """3D MedSeg Hub v2.0 原生独立桌面工作站主窗口。"""

    def __init__(self, project_root: Path, mode_override: Optional[str] = None):
        super().__init__()
        self.project_root = Path(project_root).resolve()
        self.icon_svg_path = self.project_root / "assets" / "icon.svg"

        with open(self.project_root / "config" / "app_config.json", "r", encoding="utf-8") as f:
            self.app_config: Dict[str, Any] = json.load(f)
        if mode_override:
            self.app_config["execution_mode"] = mode_override

        backend_dir = str(self.project_root / "backend")
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)

        from case_store import CaseStore
        from engines import CADSEngine, GenericNNUNetEngine, MONAIEngine, TotalSegmentatorEngine
        from weight_manager import WeightManager

        self.weights_ts = (self.project_root / self.app_config["paths"]["totalsegmentator_weights"]).resolve()
        self.weights_cads = (self.project_root / self.app_config["paths"]["cads_weights"]).resolve()
        self.weights_monai = (self.project_root / self.app_config["paths"].get("monai_weights", "./weights/monai")).resolve()
        self.weights_custom = (self.project_root / self.app_config["paths"]["custom_nnunet_weights"]).resolve()
        self.outputs_root = (self.project_root / self.app_config["paths"]["outputs_root"]).resolve()
        self.records_root = (self.project_root / self.app_config["paths"].get("records_root", "./records")).resolve()
        for d in (self.weights_ts, self.weights_cads, self.weights_monai, self.weights_custom, self.outputs_root, self.records_root):
            d.mkdir(parents=True, exist_ok=True)

        def _opt_src(rel: Optional[str]) -> Optional[Path]:
            s = (rel or "").strip()
            return (self.project_root / s).resolve() if s else None

        ts_src = _opt_src(self.app_config.get("external_codebases", {}).get("totalsegmentator_src"))
        cads_src = _opt_src(self.app_config.get("external_codebases", {}).get("cads_src"))
        monai_src = _opt_src(self.app_config.get("external_codebases", {}).get("monai_src"))

        self.engines = {
            "totalsegmentator": TotalSegmentatorEngine(self.weights_ts, ts_src, self.project_root),
            "cads": CADSEngine(self.weights_cads, cads_src, self.project_root),
            "monai": MONAIEngine(self.weights_monai, monai_src, self.project_root),
            "custom_nnunet": GenericNNUNetEngine(self.weights_custom, project_root=self.project_root),
        }
        self.weight_manager = WeightManager(self.project_root, self.app_config, self.engines)
        self.case_store = CaseStore(self.records_root / "cases.db")

        self.seg_worker: Optional[SegmentationWorker] = None
        self.batch_worker: Optional[BatchSegmentationWorker] = None
        self.export_worker: Optional[MeshExportWorker] = None

        self.selected_series_uid: Optional[str] = None
        self.batch_queue_paths: List[Path] = []
        self.current_stats: List[Dict[str, Any]] = []
        self.current_label_map: Dict[int, Dict[str, str]] = {}
        self.last_output_dir: Optional[str] = None
        self.last_excel_path: Optional[str] = None
        self.last_html_path: Optional[str] = None
        self.last_mask_path: Optional[str] = None
        self.last_mesh_dir: Optional[str] = None
        self.host_vram_gb: Optional[float] = None
        self.presets: List[Dict[str, Any]] = []

        self.setWindowTitle(f"{self.app_config['app_name']} v{self.app_config['version']} — {self.app_config['app_subtitle']}")
        self.setWindowIcon(svg_to_qicon(self.icon_svg_path, 128))
        self.resize(1540, 930)
        self.setAcceptDrops(True)

        self._build_menus_and_toolbar()
        self._build_central_viewer()
        self._build_left_dock()
        self._build_right_dock()
        self._build_statusbar()
        self._load_presets()
        self._detect_hardware()
        self._refresh_history_table()

    # ── Drag & Drop ──────────────────────────────────────────────────────────
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if not urls:
            return
        local_path = Path(urls[0].toLocalFile())
        if local_path.exists():
            self._handle_selected_input(local_path)

    # ── Menus & Toolbar ──────────────────────────────────────────────────────
    def _build_menus_and_toolbar(self) -> None:
        menubar = self.menuBar()

        menu_file = menubar.addMenu("文件(&F)")
        act_open_img = QAction("打开医学影像 (.nii/.nii.gz/.nrrd/.mha)...", self)
        act_open_img.triggered.connect(self._pick_image_file)
        act_open_dcm = QAction("打开 DICOM 序列目录...", self)
        act_open_dcm.triggered.connect(self._pick_dicom_dir)
        act_open_mask = QAction("叠加已有分割掩膜 (.nii.gz)...", self)
        act_open_mask.triggered.connect(self._pick_mask_overlay)
        act_open_out = QAction("打开输出目录", self)
        act_open_out.triggered.connect(self._open_output_folder)
        act_exit = QAction("退出软件", self)
        act_exit.triggered.connect(self.close)
        for a in (act_open_img, act_open_dcm, act_open_mask):
            menu_file.addAction(a)
        menu_file.addSeparator()
        menu_file.addAction(act_open_out)
        menu_file.addSeparator()
        menu_file.addAction(act_exit)

        menu_models = menubar.addMenu("生态与设置(&M)")
        act_hub = QAction("模型与权重中心（子项目 / 离线包）...", self)
        act_hub.triggered.connect(self._open_model_hub)
        act_settings = QAction("系统设置与 Docker 引擎...", self)
        act_settings.triggered.connect(self._open_settings)
        act_shortcut = QAction("同步桌面快捷方式...", self)
        act_shortcut.triggered.connect(self._open_shortcut_dialog)
        menu_models.addAction(act_hub)
        menu_models.addAction(act_settings)
        menu_models.addAction(act_shortcut)

        menu_help = menubar.addMenu("帮助(&H)")
        act_about = QAction("关于 3D MedSeg Hub", self)
        act_about.triggered.connect(self._show_about)
        menu_help.addAction(act_about)

        toolbar = QToolBar("主工具栏")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        toolbar.addAction(act_open_img)
        toolbar.addAction(act_open_dcm)
        toolbar.addAction(act_open_mask)
        toolbar.addSeparator()
        toolbar.addAction(act_hub)
        toolbar.addAction(act_settings)
        toolbar.addAction(act_shortcut)
        toolbar.addAction(act_open_out)

    def _build_central_viewer(self) -> None:
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(6, 6, 6, 6)
        self.viewer = MPRViewerWidget(self.icon_svg_path)
        lay.addWidget(self.viewer)
        self.setCentralWidget(container)

    # ── Left Dock (3 tabs: Single / Batch / History) ─────────────────────────
    def _build_left_dock(self) -> None:
        dock = QDockWidget("病例工作流与记录", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        dock.setMinimumWidth(360)

        self.left_tabs = QTabWidget()
        self.left_tabs.addTab(self._build_single_tab(), "单病例分割")
        self.left_tabs.addTab(self._build_batch_tab(), "批量队列")
        self.left_tabs.addTab(self._build_history_tab(), "病例记录")
        dock.setWidget(self.left_tabs)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

    def _build_single_tab(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(7)

        # 1. Input
        g_in = QGroupBox("1. 医学影像输入（支持拖拽）")
        v_in = QVBoxLayout(g_in)
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("选择 NIfTI / NRRD / MHA 或 DICOM 目录...")
        v_in.addWidget(self.input_edit)
        self.lbl_modality_badge = QLabel("模态识别：等待加载影像")
        self.lbl_modality_badge.setStyleSheet("color: #8fd3e8; font-size: 11.5px;")
        v_in.addWidget(self.lbl_modality_badge)
        h_btn = QHBoxLayout()
        b_img = QPushButton("选择影像文件")
        b_img.clicked.connect(self._pick_image_file)
        b_dcm = QPushButton("选择 DICOM 目录")
        b_dcm.clicked.connect(self._pick_dicom_dir)
        h_btn.addWidget(b_img)
        h_btn.addWidget(b_dcm)
        v_in.addLayout(h_btn)
        lay.addWidget(g_in)

        # 2. Clinical presets
        g_pre = QGroupBox("2. 多科室临床一键预设")
        v_pre = QVBoxLayout(g_pre)
        self.preset_list = QListWidget()
        self.preset_list.setMaximumHeight(165)
        self.preset_list.currentRowChanged.connect(self._on_preset_selected)
        v_pre.addWidget(self.preset_list)
        lay.addWidget(g_pre)

        # 3. Engine & params
        g_eng = QGroupBox("3. 分割引擎与导出选项")
        v_eng = QVBoxLayout(g_eng)
        v_eng.addWidget(QLabel("分割子项目引擎:"))
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("TotalSegmentator v2 (CT/MR 全身)", "totalsegmentator")
        self.engine_combo.addItem("CADS v1.0 (167 CT 精细结构)", "cads")
        self.engine_combo.addItem("MONAI / VISTA3D (Model Zoo)", "monai")
        self.engine_combo.addItem("通用 nnU-Net v2 (自定义/社区)", "custom_nnunet")
        v_eng.addWidget(self.engine_combo)

        v_eng.addWidget(QLabel("任务 / Task / Bundle:"))
        self.task_edit = QLineEdit("total")
        v_eng.addWidget(self.task_edit)

        self.chk_fast = QCheckBox("快速模式 (3mm 低显存初筛)")
        self.chk_fast.setChecked(True)
        self.chk_cpu = QCheckBox("强制 CPU 推理")
        self.chk_report = QCheckBox("自动生成临床 HTML 图文报告")
        self.chk_report.setChecked(bool((self.app_config.get("defaults") or {}).get("auto_generate_report", True)))
        self.chk_mesh = QCheckBox("自动导出 3D 网格 (STL/OBJ)")
        self.chk_mesh.setChecked(bool((self.app_config.get("defaults") or {}).get("auto_export_meshes", False)))
        for c in (self.chk_fast, self.chk_cpu, self.chk_report, self.chk_mesh):
            v_eng.addWidget(c)

        h_run = QHBoxLayout()
        self.btn_run = QPushButton("开始 3D 分割与分析")
        self.btn_run.setObjectName("PrimaryButton")
        self.btn_run.clicked.connect(self._start_segmentation)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setObjectName("DangerButton")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_segmentation)
        h_run.addWidget(self.btn_run, 1)
        h_run.addWidget(self.btn_cancel)
        v_eng.addLayout(h_run)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        v_eng.addWidget(self.progress)
        lay.addWidget(g_eng)

        # 4. Log
        g_log = QGroupBox("运行日志")
        v_log = QVBoxLayout(g_log)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(120)
        v_log.addWidget(self.log_box)
        lay.addWidget(g_log)

        lay.addStretch()
        return panel

    def _build_batch_tab(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        info = QLabel("将多个 NIfTI 文件或 DICOM 目录加入队列，无人值守依次分割并自动导出队列汇总 Excel。")
        info.setWordWrap(True)
        info.setStyleSheet("color: #9bb0cb; font-size: 12px;")
        lay.addWidget(info)

        hb = QHBoxLayout()
        b_add_files = QPushButton("添加文件")
        b_add_files.clicked.connect(self._batch_add_files)
        b_add_dir = QPushButton("扫描文件夹")
        b_add_dir.clicked.connect(self._batch_scan_folder)
        b_clear = QPushButton("清空")
        b_clear.clicked.connect(self._batch_clear)
        hb.addWidget(b_add_files)
        hb.addWidget(b_add_dir)
        hb.addWidget(b_clear)
        lay.addLayout(hb)

        self.batch_list = QListWidget()
        lay.addWidget(self.batch_list, 1)

        self.batch_progress = QProgressBar()
        self.batch_progress.setRange(0, 100)
        lay.addWidget(self.batch_progress)

        hr = QHBoxLayout()
        self.btn_batch_run = QPushButton("启动批量分割队列")
        self.btn_batch_run.setObjectName("PrimaryButton")
        self.btn_batch_run.clicked.connect(self._start_batch)
        self.btn_batch_cancel = QPushButton("停止")
        self.btn_batch_cancel.setObjectName("DangerButton")
        self.btn_batch_cancel.setEnabled(False)
        self.btn_batch_cancel.clicked.connect(self._cancel_batch)
        hr.addWidget(self.btn_batch_run, 1)
        hr.addWidget(self.btn_batch_cancel)
        lay.addLayout(hr)
        return panel

    def _build_history_tab(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        hs = QHBoxLayout()
        self.hist_search = QLineEdit()
        self.hist_search.setPlaceholderText("搜索病例名、患者ID或任务...")
        self.hist_search.textChanged.connect(self._refresh_history_table)
        btn_ref = QPushButton("刷新")
        btn_ref.clicked.connect(self._refresh_history_table)
        hs.addWidget(self.hist_search, 1)
        hs.addWidget(btn_ref)
        lay.addLayout(hs)

        self.hist_table = QTableWidget(0, 4)
        self.hist_table.setHorizontalHeaderLabels(["时间", "病例", "引擎/任务", "结构数"])
        self.hist_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.hist_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.hist_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.hist_table.cellDoubleClicked.connect(self._on_history_double_click)
        lay.addWidget(self.hist_table, 1)

        ha = QHBoxLayout()
        btn_load = QPushButton("载入选中病例")
        btn_load.clicked.connect(self._load_selected_history_case)
        btn_cohort = QPushButton("导出队列汇总 Excel")
        btn_cohort.setObjectName("WarmButton")
        btn_cohort.clicked.connect(self._export_cohort_excel)
        btn_del = QPushButton("删除记录")
        btn_del.clicked.connect(self._delete_selected_history_case)
        ha.addWidget(btn_load)
        ha.addWidget(btn_cohort)
        ha.addWidget(btn_del)
        lay.addLayout(ha)
        return panel

    # ── Right Dock (2 tabs: 3D Analysis / Exports & Reports) ─────────────────
    def _build_right_dock(self) -> None:
        dock = QDockWidget("3D 定量分析与临床报告", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        dock.setMinimumWidth(380)

        self.right_tabs = QTabWidget()
        self.right_tabs.addTab(self._build_stats_tab(), "3D 定量分析")
        self.right_tabs.addTab(self._build_export_tab(), "导出与 3D 报告")
        dock.setWidget(self.right_tabs)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

    def _build_stats_tab(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        hf = QHBoxLayout()
        self.stats_filter = QLineEdit()
        self.stats_filter.setPlaceholderText("筛选器官 (中文/英文/ID)...")
        self.stats_filter.textChanged.connect(self._populate_stats_table)
        btn_show_all = QPushButton("全显")
        btn_show_all.clicked.connect(lambda: self._set_all_organs_checked(True))
        btn_hide_all = QPushButton("全隐")
        btn_hide_all.clicked.connect(lambda: self._set_all_organs_checked(False))
        hf.addWidget(self.stats_filter, 1)
        hf.addWidget(btn_show_all)
        hf.addWidget(btn_hide_all)
        lay.addLayout(hf)

        self.stats_table = QTableWidget(0, 6)
        self.stats_table.setHorizontalHeaderLabels(["显", "ID", "结构名称 (中/英)", "体积 mL", "表面积 cm²", "均值 HU"])
        self.stats_table.setAlternatingRowColors(True)
        self.stats_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.stats_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.stats_table.cellClicked.connect(self._on_stat_row_clicked)
        self.stats_table.itemChanged.connect(self._on_stat_check_changed)
        lay.addWidget(self.stats_table, 1)

        g_bio = QGroupBox("临床衍生定量指标摘要")
        vb = QVBoxLayout(g_bio)
        self.lbl_biomarkers = QLabel("分割完成后自动计算：双侧脏器不对称率、肺气肿指数 LAA-950%、肝脾密度差、椎体骨密度 HU、体成分。")
        self.lbl_biomarkers.setWordWrap(True)
        self.lbl_biomarkers.setStyleSheet("color: #c2d1e6; font-size: 12px;")
        vb.addWidget(self.lbl_biomarkers)
        lay.addWidget(g_bio)

        disc = QLabel(self.app_config.get("clinical_disclaimer", ""))
        disc.setWordWrap(True)
        disc.setStyleSheet("color: #7d92b0; font-size: 11px;")
        lay.addWidget(disc)
        return panel

    def _build_export_tab(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        self.btn_excel = QPushButton("打开 4 表 Excel 定量统计")
        self.btn_excel.setEnabled(False)
        self.btn_excel.clicked.connect(self._open_excel)

        self.btn_html = QPushButton("打开临床 HTML 图文报告 (可打印 PDF)")
        self.btn_html.setObjectName("PrimaryButton")
        self.btn_html.setEnabled(False)
        self.btn_html.clicked.connect(self._open_html_report)

        self.btn_export_mesh = QPushButton("导出 3D 表面网格 (STL / OBJ)")
        self.btn_export_mesh.setEnabled(False)
        self.btn_export_mesh.clicked.connect(lambda: self._run_export("meshes"))

        self.btn_export_bin = QPushButton("导出逐器官二值掩膜 (.nii.gz)")
        self.btn_export_bin.setEnabled(False)
        self.btn_export_bin.clicked.connect(lambda: self._run_export("binary"))

        self.btn_out_dir = QPushButton("打开结果输出目录")
        self.btn_out_dir.setEnabled(False)
        self.btn_out_dir.clicked.connect(self._open_output_folder)

        for b in (self.btn_excel, self.btn_html, self.btn_export_mesh, self.btn_export_bin, self.btn_out_dir):
            lay.addWidget(b)

        self.lbl_export_info = QLabel("提示：可先在「3D 定量分析」表中勾选特定器官，再点击导出 3D 网格或二值掩膜。")
        self.lbl_export_info.setWordWrap(True)
        self.lbl_export_info.setStyleSheet("color: #9bb0cb; font-size: 12px;")
        lay.addWidget(self.lbl_export_info)
        lay.addStretch()
        return panel

    def _build_statusbar(self) -> None:
        sb = QStatusBar()
        self.setStatusBar(sb)
        self.lbl_hw = QLabel("正在检测 GPU / 内存...")
        self.lbl_weights = QLabel(f"隔离目录: {self.weight_manager.weights_root}")
        sb.addWidget(self.lbl_hw, 1)
        sb.addPermanentWidget(self.lbl_weights)

    # ── Helpers ──────────────────────────────────────────────────────────────
    def _log(self, text: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_box.appendPlainText(f"[{ts}] {text}")

    def _load_presets(self) -> None:
        reg = self.weight_manager.load_registry()
        self.presets = reg.get("clinical_presets", [])
        self.preset_list.clear()
        for p in self.presets:
            mod = f" [{p['modality']}]" if p.get("modality") else ""
            item = QListWidgetItem(f"[{p['department']}]{mod} {p['name']}")
            item.setToolTip(p.get("description", ""))
            self.preset_list.addItem(item)
        if self.presets:
            self.preset_list.setCurrentRow(0)

    def _on_preset_selected(self, row: int) -> None:
        if row < 0 or row >= len(self.presets):
            return
        p = self.presets[row]
        idx = self.engine_combo.findData(p["engine"])
        if idx >= 0:
            self.engine_combo.setCurrentIndex(idx)
        self.task_edit.setText(str(p["task"]))
        params = p.get("params", {})
        if isinstance(params.get("fast"), bool):
            self.chk_fast.setChecked(params["fast"])

    def _detect_hardware(self) -> None:
        from docker_runner import detect_docker_environment
        from runtime_manager import detect_host_hardware

        hw = detect_host_hardware()
        if hw["gpus"]:
            g = hw["gpus"][0]
            self.host_vram_gb = float(g["total_vram_gb"])
            gpu_text = f"GPU: {g['name']} ({g['total_vram_gb']} GB)"
        else:
            self.host_vram_gb = None
            gpu_text = f"CPU ({hw['cpu_cores']} 核)"

        mode = str(self.app_config.get("execution_mode", "docker")).lower()
        if mode == "docker":
            dinfo = detect_docker_environment(self.app_config)
            if not dinfo["cli_installed"]:
                d_txt = "Docker: 未安装 CLI"
            elif not dinfo["daemon_running"]:
                d_txt = "Docker: Daemon 未启动"
            else:
                d_txt = f"Docker: 运行中 (v{dinfo.get('server_version')})"
            self.lbl_hw.setText(f"模式: Docker 容器隔离 | {d_txt} | {gpu_text} | RAM {hw['ram_total_gb']} GB")
            self._log(f"运行模式=Docker | {d_txt} | {dinfo['guidance']}")
        else:
            self.lbl_hw.setText(f"模式: 本地开发子进程 | {platform.system()} | {gpu_text} | RAM {hw['ram_total_gb']} GB")
            self._log(f"硬件检测完成：{gpu_text}")

    # ── Input Selection ──────────────────────────────────────────────────────
    def _pick_image_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择医学影像文件",
            "",
            "医学影像 (*.nii.gz *.nii *.nrrd *.mha *.mhd *.dcm);;所有文件 (*.*)",
        )
        if path:
            self._handle_selected_input(Path(path))

    def _pick_dicom_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择 DICOM 序列文件夹")
        if folder:
            self._handle_selected_input(Path(folder))

    def _handle_selected_input(self, path: Path) -> None:
        from image_io import inspect_input_path, load_or_convert_to_nifti

        info = inspect_input_path(path)
        self.selected_series_uid = None
        if info["kind"] == "missing":
            QMessageBox.warning(self, "路径无效", f"找不到文件或目录: {path}")
            return

        if info["kind"] == "dicom_dir":
            series = info.get("series") or []
            if len(series) > 1:
                dlg = DicomSeriesDialog(series, self)
                if dlg.exec() != QDialog.Accepted:
                    return
                self.selected_series_uid = dlg.selected_uid
            elif series:
                self.selected_series_uid = series[0]["series_uid"]

            self.input_edit.setText(str(path))
            mod = series[0].get("modality", "CT") if series else "CT"
            self.lbl_modality_badge.setText(f"已识别：DICOM 目录 ({len(series)} 序列) · 主模态: {mod}")
            self._log(f"已选择 DICOM 目录：{path.name}（共 {len(series)} 序列，推理时自动无损转换）")
            return

        self.input_edit.setText(str(path))
        self._log(f"正在加载影像预览：{path.name}")
        try:
            cache_conv = self.project_root / "cache" / "_preview_converted.nii.gz"
            nifti_p, io_meta = load_or_convert_to_nifti(path, cache_conv)
            self.viewer.load_image(nifti_p, wl_center=io_meta.get("wl_center"), wl_width=io_meta.get("wl_width"))
            mod = io_meta.get("modality", "CT")
            sz = io_meta.get("size", [])
            self.lbl_modality_badge.setText(f"自动识别：{mod} | 尺寸 {sz} | 推荐窗 L{io_meta.get('wl_center'):.0f}/W{io_meta.get('wl_width'):.0f}")
            # Auto-select recommended preset matching modality
            rec_id = io_meta.get("recommended_preset_id")
            for idx, p in enumerate(self.presets):
                if p.get("id") == rec_id:
                    self.preset_list.setCurrentRow(idx)
                    break
            self._log(f"预览加载成功（模态 {mod}）。")
        except Exception as exc:
            self._log(f"预览加载失败：{exc}")
            QMessageBox.warning(self, "加载失败", str(exc))

    def _pick_mask_overlay(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择已有分割掩膜叠加显示", "", "NIfTI 掩膜 (*.nii.gz *.nii);;所有文件 (*.*)"
        )
        if not path:
            return
        try:
            self.last_mask_path = path
            self.btn_export_mesh.setEnabled(True)
            self.btn_export_bin.setEnabled(True)
            self.viewer.load_mask(Path(path))
            self._log(f"已叠加显示分割掩膜：{Path(path).name}")
        except Exception as exc:
            QMessageBox.warning(self, "掩膜加载失败", str(exc))

    # ── Single Case Segmentation ─────────────────────────────────────────────
    def _current_params(self) -> Dict[str, Any]:
        engine_id = self.engine_combo.currentData()
        task = self.task_edit.text().strip() or "total"
        params: Dict[str, Any] = {
            "fast": self.chk_fast.isChecked(),
            "device": "cpu" if self.chk_cpu.isChecked() else "gpu",
        }
        row = self.preset_list.currentRow()
        if 0 <= row < len(self.presets):
            p = self.presets[row]
            if p["engine"] == engine_id and str(p["task"]) == task:
                if "tasks" in p.get("params", {}):
                    params["tasks"] = p["params"]["tasks"]
                if "roi_subset" in p.get("params", {}):
                    params["roi_subset"] = p["params"]["roi_subset"]
        return params

    def _start_segmentation(self) -> None:
        in_str = self.input_edit.text().strip()
        if not in_str or not Path(in_str).exists():
            QMessageBox.warning(self, "缺少输入", "请先选择或拖入有效的医学影像文件或 DICOM 目录。")
            return
        if self.seg_worker and self.seg_worker.isRunning():
            QMessageBox.information(self, "运行中", "已有分割任务正在执行。")
            return

        engine_id = self.engine_combo.currentData()
        engine = self.engines[engine_id]
        task = self.task_edit.text().strip() or "total"
        params = self._current_params()

        job_dir = self.outputs_root / f"seg_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress.setValue(2)
        self._log(f"启动隔离推理：引擎={engine_id}, 任务={task}, 输出={job_dir}")

        self.seg_worker = SegmentationWorker(
            project_root=self.project_root,
            engine_id=engine_id,
            weights_dir=engine.weights_dir,
            source_dir=engine.source_dir,
            input_path=Path(in_str),
            output_dir=job_dir,
            task=task,
            params=params,
            app_config=self.app_config,
            case_store=self.case_store,
            series_uid=self.selected_series_uid,
            compute_stats=True,
            export_meshes=self.chk_mesh.isChecked(),
            generate_report=self.chk_report.isChecked(),
        )
        self.seg_worker.progress_changed.connect(self._on_seg_progress)
        self.seg_worker.finished_ok.connect(self._on_seg_finished)
        self.seg_worker.failed.connect(self._on_seg_failed)
        self.seg_worker.start()

    def _cancel_segmentation(self) -> None:
        if self.seg_worker and self.seg_worker.isRunning():
            self.seg_worker.cancel()
            self._log("正在发送取消信号...")

    def _on_seg_progress(self, pct: int, msg: str) -> None:
        self.progress.setValue(pct)
        self._log(msg)

    def _on_seg_finished(self, res: Dict[str, Any]) -> None:
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress.setValue(100)

        self.last_output_dir = res.get("output_dir")
        self.last_excel_path = res.get("excel_path")
        self.last_html_path = res.get("html_report_path")
        self.last_mask_path = res.get("primary_mask_path")
        self.last_mesh_dir = res.get("mesh_dir")
        self.current_label_map = res.get("label_map") or {}
        self.current_stats = res.get("stats") or []

        self.btn_out_dir.setEnabled(bool(self.last_output_dir))
        self.btn_excel.setEnabled(bool(self.last_excel_path))
        self.btn_html.setEnabled(bool(self.last_html_path))
        self.btn_export_mesh.setEnabled(bool(self.last_mask_path))
        self.btn_export_bin.setEnabled(bool(self.last_mask_path))

        # Always reload working input so sequential DICOM cases refresh cleanly!
        try:
            io_meta = res.get("io_meta") or {}
            if res.get("working_input") and Path(res["working_input"]).exists():
                self.viewer.load_image(
                    Path(res["working_input"]),
                    wl_center=io_meta.get("wl_center"),
                    wl_width=io_meta.get("wl_width"),
                )
            if self.last_mask_path and Path(self.last_mask_path).exists():
                self.viewer.load_mask(Path(self.last_mask_path), label_map=self.current_label_map)
        except Exception as exc:
            self._log(f"自动刷新阅片器提示：{exc}")

        self._populate_stats_table()
        self._update_biomarkers_panel(res.get("biomarkers") or {})
        self._refresh_history_table()
        for w in res.get("warnings") or []:
            self._log(f"提示：{w}")

        self._log(f"分割完成！共分析 {len(self.current_stats)} 个解剖结构，耗时 {res.get('elapsed_sec', '-')}s。")
        QMessageBox.information(self, "分割完成", f"3D 分割与定量分析已完成！\n输出目录：\n{self.last_output_dir}")

    def _on_seg_failed(self, err: str) -> None:
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self._log(f"分割失败：{err}")
        QMessageBox.critical(self, "分割失败", f"推理过程发生错误：\n{err}")

    # ── Stats Table & Biomarkers ─────────────────────────────────────────────
    def _populate_stats_table(self) -> None:
        q = self.stats_filter.text().strip().lower()
        rows = [
            r
            for r in self.current_stats
            if not q
            or q in str(r.get("label_id", "")).lower()
            or q in str(r.get("structure_name_zh", "")).lower()
            or q in str(r.get("structure_name_en", "")).lower()
        ]
        self.stats_table.blockSignals(True)
        self.stats_table.setRowCount(len(rows))
        for r_idx, item in enumerate(rows):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            chk.setCheckState(Qt.Checked)
            chk.setData(Qt.UserRole, item)
            self.stats_table.setItem(r_idx, 0, chk)
            self.stats_table.setItem(r_idx, 1, QTableWidgetItem(str(item["label_id"])))
            self.stats_table.setItem(r_idx, 2, QTableWidgetItem(str(item.get("structure_name", ""))))
            self.stats_table.setItem(r_idx, 3, QTableWidgetItem(str(item.get("volume_ml", "-"))))
            self.stats_table.setItem(r_idx, 4, QTableWidgetItem(str(item.get("surface_area_cm2", "-"))))
            self.stats_table.setItem(
                r_idx, 5, QTableWidgetItem("-" if item.get("mean_intensity") is None else str(item["mean_intensity"]))
            )
        self.stats_table.blockSignals(False)

    def _on_stat_row_clicked(self, row: int, _col: int) -> None:
        chk = self.stats_table.item(row, 0)
        if not chk:
            return
        data = chk.data(Qt.UserRole)
        if isinstance(data, dict) and data.get("centroid_voxel"):
            x, y, z = data["centroid_voxel"]
            self.viewer.jump_to_voxel(int(round(x)), int(round(y)), int(round(z)))

    def _checked_label_ids(self) -> Set[int]:
        ids: Set[int] = set()
        for r in range(self.stats_table.rowCount()):
            it = self.stats_table.item(r, 0)
            if it and it.checkState() == Qt.Checked:
                data = it.data(Qt.UserRole)
                if isinstance(data, dict):
                    ids.add(int(data["label_id"]))
        return ids

    def _on_stat_check_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0 and self.viewer.mask is not None:
            ids = self._checked_label_ids()
            self.viewer.set_visible_labels(ids)

    def _set_all_organs_checked(self, checked: bool) -> None:
        state = Qt.Checked if checked else Qt.Unchecked
        self.stats_table.blockSignals(True)
        for r in range(self.stats_table.rowCount()):
            it = self.stats_table.item(r, 0)
            if it:
                it.setCheckState(state)
        self.stats_table.blockSignals(False)
        if self.viewer.mask is not None:
            self.viewer.set_visible_labels(self._checked_label_ids() if checked else set())

    def _update_biomarkers_panel(self, bio: Dict[str, Any]) -> None:
        if not bio:
            return
        lines = [
            f"检出结构：{bio.get('total_structures', 0)} 个  |  总体积：{bio.get('total_segmented_volume_ml', 0)} mL"
        ]
        pul = bio.get("pulmonary") or {}
        if pul:
            laa = f" · LAA-950%: {pul['laa_950_pct']}%" if "laa_950_pct" in pul else ""
            lines.append(f"肺部定量：总肺 {pul.get('total_lung_volume_ml', '-')} mL{laa}")
        hep = bio.get("hepatic") or {}
        if hep:
            ls = f" · L-S 差值 {hep['liver_minus_spleen_hu']} HU" if "liver_minus_spleen_hu" in hep else ""
            lines.append(f"肝脏定量：体积 {hep.get('liver_volume_ml', '-')} mL · 均值 {hep.get('liver_mean_hu', '-')} HU{ls}")
        sym = bio.get("symmetry") or []
        if sym:
            top_s = sym[0]
            lines.append(f"双侧对称示例：{top_s['organ_zh']} 左 {top_s['left_volume_ml']} / 右 {top_s['right_volume_ml']} mL (不对称 {top_s['asymmetry_pct']}%)")
        self.lbl_biomarkers.setText("\n".join(lines))

    # ── Batch Queue ──────────────────────────────────────────────────────────
    def _batch_add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择待批处理影像", "", "医学影像 (*.nii.gz *.nii *.nrrd *.mha *.mhd);;所有文件 (*.*)"
        )
        for fp in files:
            p = Path(fp)
            if p not in self.batch_queue_paths:
                self.batch_queue_paths.append(p)
                self.batch_list.addItem(str(p))

    def _batch_scan_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择包含多个病例的文件夹")
        if not folder:
            return
        from batch_runner import discover_cases_in_directory

        cases = discover_cases_in_directory(Path(folder))
        for p in cases:
            if p not in self.batch_queue_paths:
                self.batch_queue_paths.append(p)
                self.batch_list.addItem(str(p))
        self._log(f"批量扫描完成，新增 {len(cases)} 例。")

    def _batch_clear(self) -> None:
        self.batch_queue_paths.clear()
        self.batch_list.clear()

    def _start_batch(self) -> None:
        if not self.batch_queue_paths:
            QMessageBox.information(self, "队列为空", "请先添加影像文件或扫描病例文件夹。")
            return
        if self.batch_worker and self.batch_worker.isRunning():
            return
        engine_id = self.engine_combo.currentData()
        task = self.task_edit.text().strip() or "total"
        self.btn_batch_run.setEnabled(False)
        self.btn_batch_cancel.setEnabled(True)
        self.batch_worker = BatchSegmentationWorker(
            project_root=self.project_root,
            app_config=self.app_config,
            case_store=self.case_store,
            input_paths=list(self.batch_queue_paths),
            engine_id=engine_id,
            task=task,
            params=self._current_params(),
            export_meshes=self.chk_mesh.isChecked(),
            generate_report=self.chk_report.isChecked(),
        )
        self.batch_worker.progress_changed.connect(lambda p, m: (self.batch_progress.setValue(p), self._log(m)))
        self.batch_worker.finished_ok.connect(self._on_batch_finished)
        self.batch_worker.failed.connect(self._on_batch_failed)
        self.batch_worker.start()

    def _cancel_batch(self) -> None:
        if self.batch_worker and self.batch_worker.isRunning():
            self.batch_worker.cancel()

    def _on_batch_finished(self, res: Dict[str, Any]) -> None:
        self.btn_batch_run.setEnabled(True)
        self.btn_batch_cancel.setEnabled(False)
        self.batch_progress.setValue(100)
        self._refresh_history_table()
        QMessageBox.information(
            self,
            "批处理完成",
            f"成功：{len(res.get('completed_case_ids') or [])} 例\n"
            f"失败：{len(res.get('failed_items') or [])} 例\n"
            f"队列汇总 Excel：{res.get('cohort_excel_path') or '无'}",
        )

    def _on_batch_failed(self, err: str) -> None:
        self.btn_batch_run.setEnabled(True)
        self.btn_batch_cancel.setEnabled(False)
        QMessageBox.critical(self, "批处理失败", err)

    # ── SQLite History ───────────────────────────────────────────────────────
    def _refresh_history_table(self) -> None:
        cases = self.case_store.list_cases(search_query=self.hist_search.text())
        self.hist_table.setRowCount(len(cases))
        for r, c in enumerate(cases):
            it0 = QTableWidgetItem(str(c.get("created_at", ""))[:16].replace("T", " "))
            it0.setData(Qt.UserRole, c["case_id"])
            self.hist_table.setItem(r, 0, it0)
            self.hist_table.setItem(r, 1, QTableWidgetItem(str(c.get("input_name", ""))))
            self.hist_table.setItem(r, 2, QTableWidgetItem(f"{c['engine']}/{c['task']}"))
            self.hist_table.setItem(r, 3, QTableWidgetItem(str(c.get("num_structures", 0))))

    def _selected_history_case_id(self) -> Optional[str]:
        rows = self.hist_table.selectionModel().selectedRows()
        if not rows:
            return None
        it = self.hist_table.item(rows[0].row(), 0)
        return it.data(Qt.UserRole) if it else None

    def _on_history_double_click(self, _row: int, _col: int) -> None:
        self._load_selected_history_case()

    def _load_selected_history_case(self) -> None:
        cid = self._selected_history_case_id()
        if not cid:
            return
        c = self.case_store.get_case(cid)
        if not c:
            return
        self.last_output_dir = c.get("output_dir") or None
        self.last_excel_path = c.get("excel_path") or None
        self.last_html_path = c.get("html_report_path") or None
        self.last_mask_path = c.get("primary_mask_path") or None
        self.last_mesh_dir = c.get("mesh_dir") or None
        self.btn_out_dir.setEnabled(bool(self.last_output_dir))
        self.btn_excel.setEnabled(bool(self.last_excel_path))
        self.btn_html.setEnabled(bool(self.last_html_path))
        self.btn_export_mesh.setEnabled(bool(self.last_mask_path))
        self.btn_export_bin.setEnabled(bool(self.last_mask_path))

        try:
            wi = c.get("working_input") or c.get("input_path")
            if wi and Path(wi).exists():
                self.viewer.load_image(Path(wi))
            if self.last_mask_path and Path(self.last_mask_path).exists():
                self.viewer.load_mask(Path(self.last_mask_path))
            jpath = Path(c.get("output_dir") or "") / "segmentation_statistics.json"
            if jpath.exists():
                jdata = json.loads(jpath.read_text(encoding="utf-8"))
                self.current_stats = jdata.get("structures") or []
                self._populate_stats_table()
                self._update_biomarkers_panel(jdata.get("biomarkers") or {})
            self._log(f"已从历史记录重新载入病例：{c.get('input_name')}")
        except Exception as exc:
            QMessageBox.warning(self, "载入失败", str(exc))

    def _export_cohort_excel(self) -> None:
        out_path, _ = QFileDialog.getSaveFileName(
            self, "导出队列汇总 Excel", str(self.outputs_root / "cohort_summary.xlsx"), "Excel (*.xlsx)"
        )
        if not out_path:
            return
        p = self.case_store.export_cohort_excel(None, Path(out_path))
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def _delete_selected_history_case(self) -> None:
        cid = self._selected_history_case_id()
        if not cid:
            return
        self.case_store.delete_case(cid)
        self._refresh_history_table()

    # ── Exports & Dialogs ────────────────────────────────────────────────────
    def _run_export(self, mode: str) -> None:
        if not self.last_mask_path or not Path(self.last_mask_path).exists():
            QMessageBox.information(self, "提示", "当前没有可导出的分割掩膜。")
            return
        out_dir = Path(self.last_output_dir) if self.last_output_dir else self.outputs_root
        sel = list(self._checked_label_ids()) if self.stats_table.rowCount() > 0 else None
        self.btn_export_mesh.setEnabled(False)
        self.btn_export_bin.setEnabled(False)
        self.export_worker = MeshExportWorker(
            mask_path=Path(self.last_mask_path),
            output_dir=out_dir,
            label_map=self.current_label_map,
            mode=mode,
            selected_labels=sel,
        )
        self.export_worker.finished_ok.connect(self._on_export_done)
        self.export_worker.failed.connect(self._on_export_failed)
        self.export_worker.start()

    def _on_export_done(self, info: Dict[str, Any]) -> None:
        self.btn_export_mesh.setEnabled(True)
        self.btn_export_bin.setEnabled(True)
        target = info.get("mesh_dir") or info.get("dir")
        QMessageBox.information(self, "导出完成", f"已成功导出 {info.get('count', 0)} 个结构文件至：\n{target}")

    def _on_export_failed(self, err: str) -> None:
        self.btn_export_mesh.setEnabled(True)
        self.btn_export_bin.setEnabled(True)
        QMessageBox.critical(self, "导出失败", err)

    def _open_model_hub(self) -> None:
        dlg = ModelHubDialog(self.weight_manager, host_vram_gb=self.host_vram_gb, parent=self)
        dlg.exec()

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self.project_root, self.app_config, self)
        if dlg.exec() == QDialog.Accepted:
            self._log("系统设置已保存。")
            self._detect_hardware()

    def _open_shortcut_dialog(self) -> None:
        dlg = ShortcutSyncDialog(self.project_root, self.app_config, self)
        dlg.exec()

    def _open_excel(self) -> None:
        if self.last_excel_path and Path(self.last_excel_path).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.last_excel_path))

    def _open_html_report(self) -> None:
        if self.last_html_path and Path(self.last_html_path).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.last_html_path))

    def _open_output_folder(self) -> None:
        target = self.last_output_dir or str(self.outputs_root)
        if os.name == "nt":
            subprocess.Popen(["explorer", str(Path(target).resolve())])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(target))

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "关于 3D MedSeg Hub",
            f"<b>{self.app_config['app_name']}</b> v{self.app_config['version']}<br><br>"
            "原生独立桌面端多引擎医学影像 3D 智能分割与定量分析工作站。<br>"
            "子项目生态：TotalSegmentator v2 · CADS (167) · MONAI / VISTA3D · 通用 nnU-Net v2。<br>"
            "支持子进程隔离推理、GitHub Releases 权重同步、医院内网离线 .segpkg 部署、<br>"
            "3D 形态学/临床衍生指标、STL/OBJ 网格导出、HTML 图文报告与 SQLite 批量档案。<br><br>"
            f"<small>{self.app_config.get('clinical_disclaimer', '')}</small>",
        )
