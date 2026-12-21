"""
Interactive 4th-quadrant 3D Viewer Widget for 3D MedSeg Hub.

Primary renderer: pure NumPy + Qt depth-shaded multi-organ surface projection &
MIP mode (guaranteed zero OpenGL/VTK driver crashes on hospital Windows PCs).
Optional accelerator: opens a full interactive PyVista/VTK 3D mesh window when
`pyvista` is installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Set

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class Volume3DWidget(QWidget):
    """Interactive 3D multi-organ surface & MIP viewer with drag-to-rotate."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.volume: Optional[np.ndarray] = None
        self.mask: Optional[np.ndarray] = None
        self.mask_path: Optional[Path] = None
        self.visible_labels: Optional[Set[int]] = None
        self.azimuth: float = 28.0
        self.elevation: float = 15.0
        self.mode: str = "surface"  # "surface" | "mip"
        self._drag_pos = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 5, 6, 6)
        lay.setSpacing(4)

        top = QHBoxLayout()
        lbl = QLabel("3D · 交互视图")
        lbl.setStyleSheet("color: #a29bfe; font-weight: 700; font-size: 12px;")
        top.addWidget(lbl)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("3D 器官表面", "surface")
        self.mode_combo.addItem("MIP 最大密度", "mip")
        self.mode_combo.setFixedHeight(24)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        top.addWidget(self.mode_combo)

        top.addStretch()
        for text, az, el in [("正", 0, 0), ("背", 180, 0), ("左", 90, 0), ("右", -90, 0), ("顶", 0, 80)]:
            b = QPushButton(text)
            b.setFixedSize(26, 22)
            b.setStyleSheet("padding: 1px; font-size: 11px;")
            b.clicked.connect(lambda _=False, a=az, e=el: self.set_camera(a, e))
            top.addWidget(b)

        self.btn_vtk = QPushButton("VTK窗口")
        self.btn_vtk.setFixedHeight(22)
        self.btn_vtk.setStyleSheet("padding: 1px 6px; font-size: 11px;")
        self.btn_vtk.clicked.connect(self._open_pyvista_window)
        top.addWidget(self.btn_vtk)
        lay.addLayout(top)

        self.canvas = QLabel("加载掩膜或影像后支持拖拽旋转 3D 视图")
        self.canvas.setAlignment(Qt.AlignCenter)
        self.canvas.setStyleSheet("background-color: #05070b; color: #5b6d87; border: none;")
        self.canvas.setMinimumSize(180, 160)
        self.canvas.setMouseTracking(True)
        lay.addWidget(self.canvas, 1)

        self.hint_lbl = QLabel("左键拖拽旋转 · 快捷视角按钮切换")
        self.hint_lbl.setStyleSheet("color: #7d92b0; font-size: 11px;")
        self.hint_lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.hint_lbl)

    def set_data(
        self,
        volume: Optional[np.ndarray],
        mask: Optional[np.ndarray],
        mask_path: Optional[Path] = None,
        visible_labels: Optional[Set[int]] = None,
    ) -> None:
        self.volume = volume
        self.mask = mask
        self.mask_path = mask_path
        self.visible_labels = visible_labels
        self.render_view()

    def set_visible_labels(self, labels: Optional[Set[int]]) -> None:
        self.visible_labels = labels
        if self.mask is not None:
            self.render_view()

    def set_camera(self, azimuth: float, elevation: float) -> None:
        self.azimuth = float(azimuth)
        self.elevation = float(elevation)
        self.render_view()

    def _on_mode_changed(self) -> None:
        self.mode = self.mode_combo.currentData() or "surface"
        self.render_view()

    def _render_mip(self) -> np.ndarray:
        if self.volume is None:
            return np.full((220, 220, 3), 10, dtype=np.uint8)
        vol = self.volume
        step = max(1, max(vol.shape) // 96)
        small = vol[::step, ::step, ::step]
        # Rotate index projection coarsely according to azimuth
        az = self.azimuth % 360
        if 45 <= az < 135 or 225 <= az < 315:
            mip = np.max(small, axis=0)
        elif abs(self.elevation) > 45:
            mip = np.max(small, axis=2)
        else:
            mip = np.max(small, axis=1)
        mip = np.rot90(mip)
        p05, p99 = float(np.percentile(mip, 5)), float(np.percentile(mip, 99.5))
        norm = np.clip((mip - p05) / max(p99 - p05, 1e-3), 0.0, 1.0)
        g = (norm * 255.0).astype(np.uint8)
        return np.stack([g, g, g], axis=-1)

    def render_view(self) -> None:
        if self.mode == "surface" and self.mask is not None and np.any(self.mask > 0):
            from report_generator import render_3d_shaded_projection

            rgb = render_3d_shaded_projection(
                self.mask,
                azimuth_deg=self.azimuth,
                elevation_deg=self.elevation,
                max_dim=112,
                visible_labels=self.visible_labels,
            )
        elif self.volume is not None:
            rgb = self._render_mip()
        else:
            self.canvas.setText("未加载掩膜或影像")
            return

        h, w, _ = rgb.shape
        rgb_c = np.ascontiguousarray(rgb)
        qimg = QImage(rgb_c.data, w, h, 3 * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)
        target = self.canvas.size()
        if target.width() > 20 and target.height() > 20:
            pix = pix.scaled(target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.canvas.setPixmap(pix)
        self.hint_lbl.setText(f"视角 Az={self.azimuth:.0f}° El={self.elevation:.0f}° · 拖拽旋转")

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_pos = event.position()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_pos is not None and (event.buttons() & Qt.LeftButton):
            dx = event.position().x() - self._drag_pos.x()
            dy = event.position().y() - self._drag_pos.y()
            self._drag_pos = event.position()
            self.azimuth = (self.azimuth + dx * 0.8) % 360.0
            self.elevation = max(-85.0, min(85.0, self.elevation + dy * 0.6))
            self.render_view()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_pos = None

    def _open_pyvista_window(self) -> None:
        if self.mask_path is None or not Path(self.mask_path).exists():
            QMessageBox.information(self, "提示", "请先加载或生成分割掩膜后再打开 VTK/PyVista 3D 交互窗口。")
            return
        try:
            import nibabel as nib
            import pyvista as pv
            from skimage.measure import marching_cubes
            from report_generator import LABEL_LUT, label_ids_to_lut_indices
        except ImportError:
            QMessageBox.warning(
                self,
                "未安装 PyVista",
                "当前环境未安装 pyvista/vtk。\n\n第四象限已内置零依赖交互式 3D 视图；"
                "如需独立 VTK 网格窗口，请执行：\npip install pyvista vtk",
            )
            return

        try:
            msk_nii = nib.as_closest_canonical(nib.load(str(self.mask_path)))
            mdata = np.rint(msk_nii.get_fdata()).astype(np.int32)
            zooms = tuple(float(z) for z in msk_nii.header.get_zooms()[:3])
            labels = [int(x) for x in np.unique(mdata) if int(x) > 0]
            if self.visible_labels is not None:
                labels = [l for l in labels if l in self.visible_labels]
            if not labels:
                QMessageBox.information(self, "提示", "当前没有可见的分割标签。")
                return

            plotter = pv.Plotter(title="3D MedSeg Hub — VTK/PyVista 3D 网格")
            plotter.set_background("#0b0f17")
            for lbl in labels[:60]:
                reg = mdata == lbl
                if int(np.count_nonzero(reg)) < 8:
                    continue
                padded = np.pad(reg.astype(np.uint8), 1, mode="constant", constant_values=0)
                verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=zooms)
                pv_faces = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64), faces.astype(np.int64)])
                mesh = pv.PolyData(verts, pv_faces)
                cidx = int(label_ids_to_lut_indices(np.array([lbl]))[0])
                color = tuple(float(v) / 255.0 for v in LABEL_LUT[cidx])
                plotter.add_mesh(mesh, color=color, smooth_shading=True, opacity=0.92)
            plotter.add_axes()
            plotter.show(interactive_update=False, auto_close=False)
        except Exception as exc:
            QMessageBox.warning(self, "VTK 渲染提示", f"无法打开独立 PyVista 窗口：{exc}")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.mask is not None or self.volume is not None:
            self.render_view()
