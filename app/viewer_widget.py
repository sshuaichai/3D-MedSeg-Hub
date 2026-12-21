"""
Enhanced Native Tri-Planar MPR + 4th-Quadrant Interactive 3D Viewer Widget.

Features:
- Physical aspect ratio correction using NIfTI voxel spacing (zooms)
- Synchronized interactive crosshairs across Axial / Coronal / Sagittal
- Left-click/drag crosshair jumping, right-drag Window/Level adjustment
- Live mouse-hover readout: voxel (x,y,z), physical mm, HU/intensity, organ ZH/EN name
- Safe uint16 label LUT (never wraps label 255 to 0)
- Individual organ visibility mask filtering & click-to-jump centroid API
- Integrated 4th-quadrant Volume3DWidget + volume metadata tab
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

import nibabel as nib
import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from report_generator import LABEL_LUT, label_ids_to_lut_indices
from viewer_3d import Volume3DWidget


class SliceViewport(QFrame):
    """Single medical slice viewport with crosshairs, physical aspect ratio, right-drag W/L, and hover readout."""

    slice_changed = Signal(int)
    cursor_clicked = Signal(float, float)  # normalized (u, v) in [0, 1] on displayed image
    cursor_hovered = Signal(float, float)  # normalized (u, v)
    wl_dragged = Signal(float, float)  # (delta_width, delta_center)

    def __init__(self, title: str, accent_color: str = "#4ecdc4"):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet(
            "SliceViewport { background-color: #070a0f; border: 1px solid #263145; border-radius: 6px; }"
        )
        self.title = title
        self._max_index = 0
        self._current_index = 0
        self._crosshair_uv: Optional[Tuple[float, float]] = None
        self._image_rect = QRect()
        self._last_right_pos: Optional[QPoint] = None
        self._aspect_hw = 1.0  # physical height / width multiplier
        self._zoom_factor = 1.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 5, 6, 6)
        layout.setSpacing(4)

        top = QHBoxLayout()
        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet(f"color: {accent_color}; font-weight: 700; font-size: 12px;")
        self.lbl_index = QLabel("0 / 0")
        self.lbl_index.setStyleSheet("color: #93a7c2; font-size: 11.5px;")
        top.addWidget(self.lbl_title)
        top.addStretch()
        top.addWidget(self.lbl_index)
        layout.addLayout(top)

        self.canvas = QLabel("未加载影像")
        self.canvas.setAlignment(Qt.AlignCenter)
        self.canvas.setStyleSheet("background-color: #05070b; color: #5b6d87; border: none;")
        self.canvas.setMinimumSize(180, 160)
        self.canvas.setMouseTracking(True)
        self.canvas.installEventFilter(self)
        layout.addWidget(self.canvas, 1)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._on_slider)
        layout.addWidget(self.slider)

    def set_range(self, count: int, initial: Optional[int] = None) -> None:
        self._max_index = max(0, count - 1)
        self.slider.blockSignals(True)
        self.slider.setRange(0, self._max_index)
        idx = self._max_index // 2 if initial is None else max(0, min(self._max_index, initial))
        self.slider.setValue(idx)
        self._current_index = idx
        self.slider.blockSignals(False)
        self.lbl_index.setText(f"{idx + 1} / {count}" if count > 0 else "0 / 0")

    def set_slice_silent(self, idx: int) -> None:
        idx = max(0, min(self._max_index, int(idx)))
        if idx == self._current_index:
            return
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self._current_index = idx
        self.slider.blockSignals(False)
        self.lbl_index.setText(f"{idx + 1} / {self._max_index + 1}" if self._max_index >= 0 else "0 / 0")

    def set_crosshair(self, u: float, v: float) -> None:
        self._crosshair_uv = (max(0.0, min(1.0, float(u))), max(0.0, min(1.0, float(v))))

    def set_aspect_hw(self, aspect_hw: float) -> None:
        self._aspect_hw = max(0.1, min(10.0, float(aspect_hw)))

    def _on_slider(self, val: int) -> None:
        self._current_index = val
        self.lbl_index.setText(f"{val + 1} / {self._max_index + 1}")
        self.slice_changed.emit(val)

    def wheelEvent(self, event) -> None:
        if self._max_index <= 0:
            return
        if event.modifiers() & Qt.ControlModifier:
            factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
            self._zoom_factor = max(0.5, min(5.0, self._zoom_factor * factor))
            self.slice_changed.emit(self._current_index)
            return
        delta = 1 if event.angleDelta().y() > 0 else -1
        nxt = max(0, min(self._max_index, self._current_index + delta))
        if nxt != self._current_index:
            self.slider.setValue(nxt)

    def _pos_to_uv(self, pos) -> Optional[Tuple[float, float]]:
        r = self._image_rect
        if r.width() <= 0 or r.height() <= 0:
            return None
        u = (pos.x() - r.x()) / float(r.width())
        v = (pos.y() - r.y()) / float(r.height())
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            return (u, v)
        return None

    def eventFilter(self, obj, event) -> bool:
        if obj is self.canvas and self._max_index >= 0:
            etype = event.type()
            if etype == event.Type.MouseButtonPress:
                if event.button() == Qt.LeftButton:
                    uv = self._pos_to_uv(event.position())
                    if uv is not None:
                        self.cursor_clicked.emit(uv[0], uv[1])
                        return True
                elif event.button() == Qt.RightButton:
                    self._last_right_pos = event.position().toPoint()
                    return True
            elif etype == event.Type.MouseMove:
                if event.buttons() & Qt.LeftButton:
                    uv = self._pos_to_uv(event.position())
                    if uv is not None:
                        self.cursor_clicked.emit(uv[0], uv[1])
                        return True
                elif (event.buttons() & Qt.RightButton) and self._last_right_pos is not None:
                    cur = event.position().toPoint()
                    dx = cur.x() - self._last_right_pos.x()
                    dy = cur.y() - self._last_right_pos.y()
                    self._last_right_pos = cur
                    self.wl_dragged.emit(float(dx * 4.0), float(-dy * 2.0))
                    return True
                else:
                    uv = self._pos_to_uv(event.position())
                    if uv is not None:
                        self.cursor_hovered.emit(uv[0], uv[1])
            elif etype == event.Type.MouseButtonRelease:
                if event.button() == Qt.RightButton:
                    self._last_right_pos = None
                    return True
        return super().eventFilter(obj, event)

    def display_rgb(self, rgb: np.ndarray) -> None:
        h, w, _ = rgb.shape
        rgb_c = np.ascontiguousarray(rgb)
        qimg = QImage(rgb_c.data, w, h, 3 * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)

        # Compute physical aspect-corrected display size
        cw, ch = max(1, self.canvas.width()), max(1, self.canvas.height())
        phys_w = float(w)
        phys_h = float(h) * self._aspect_hw
        scale = min(cw / max(phys_w, 1e-3), ch / max(phys_h, 1e-3)) * self._zoom_factor
        dw = max(1, int(round(phys_w * scale)))
        dh = max(1, int(round(phys_h * scale)))

        scaled = pix.scaled(dw, dh, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)

        # Composite into canvas-sized pixmap so crosshair & exact _image_rect align perfectly
        out = QPixmap(cw, ch)
        out.fill(QColor("#05070b"))
        ox = (cw - dw) // 2
        oy = (ch - dh) // 2
        self._image_rect = QRect(ox, oy, dw, dh)

        painter = QPainter(out)
        painter.drawPixmap(ox, oy, scaled)
        if self._crosshair_uv is not None:
            cx = int(ox + self._crosshair_uv[0] * dw)
            cy = int(oy + self._crosshair_uv[1] * dh)
            pen = QPen(QColor(78, 205, 196, 155), 1, Qt.DashLine)
            painter.setPen(pen)
            painter.drawLine(ox, cy, ox + dw, cy)
            painter.drawLine(cx, oy, cx, oy + dh)
        painter.end()
        self.canvas.setPixmap(out)


class MPRViewerWidget(QWidget):
    """四分屏原生医学影像阅片器（轴/冠/矢状位联动十字线 + 物理比例 + 悬停 HU/器官 + 交互 3D 视图）。"""

    def __init__(self, icon_svg_path: Path):
        super().__init__()
        self.icon_svg_path = icon_svg_path
        self.volume: Optional[np.ndarray] = None
        self.mask: Optional[np.ndarray] = None
        self.mask_path: Optional[Path] = None
        self.affine: np.ndarray = np.eye(4)
        self.zooms: Tuple[float, float, float] = (1.0, 1.0, 1.0)
        self.wl_center: float = 40.0
        self.wl_width: float = 400.0
        self.mask_opacity: float = 0.50
        self.label_map: Dict[int, Dict[str, str]] = {}
        self.visible_labels: Optional[Set[int]] = None
        self.current_xyz: Tuple[int, int, int] = (0, 0, 0)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Top toolbar
        bar = QHBoxLayout()
        bar.setSpacing(5)
        bar.addWidget(QLabel("窗宽窗位:"))

        presets = [
            ("肺窗", -600, 1500),
            ("纵隔/软组织", 40, 400),
            ("腹窗", 50, 350),
            ("骨窗", 400, 1800),
            ("脑窗", 40, 80),
        ]
        for label, center, width in presets:
            btn = QPushButton(label)
            btn.setFixedHeight(26)
            btn.clicked.connect(lambda _=False, c=center, w=width: self.set_window_level(c, w))
            bar.addWidget(btn)

        btn_reset = QPushButton("重置视图")
        btn_reset.setFixedHeight(26)
        btn_reset.clicked.connect(self.reset_view)
        bar.addWidget(btn_reset)

        bar.addStretch()
        bar.addWidget(QLabel("透明度:"))
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(50)
        self.opacity_slider.setFixedWidth(100)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        bar.addWidget(self.opacity_slider)
        self.lbl_opacity = QLabel("50%")
        self.lbl_opacity.setFixedWidth(34)
        bar.addWidget(self.lbl_opacity)
        root.addLayout(bar)

        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)

        self.welcome_page = self._build_welcome_page()
        self.mpr_page = self._build_mpr_page()
        self.stack.addWidget(self.welcome_page)
        self.stack.addWidget(self.mpr_page)

        # Live hover readout strip
        self.lbl_readout = QLabel("就绪：支持拖拽 NIfTI / DICOM 文件夹到此窗口 · 左键点击联动十字线 · 右键拖拽调窗宽窗位 · Ctrl+滚轮缩放")
        self.lbl_readout.setStyleSheet(
            "background-color: #0e131b; color: #9bb0cb; border: 1px solid #222e42; "
            "border-radius: 4px; padding: 4px 8px; font-size: 11.5px;"
        )
        root.addWidget(self.lbl_readout)

    def _build_welcome_page(self) -> QWidget:
        page = QFrame()
        page.setStyleSheet("background-color: #0b0f17; border: 1px solid #263145; border-radius: 8px;")
        lay = QVBoxLayout(page)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(12)

        if self.icon_svg_path.exists():
            svg = QSvgWidget(str(self.icon_svg_path))
            svg.setFixedSize(168, 168)
            lay.addWidget(svg, alignment=Qt.AlignCenter)

        title = QLabel("3D MedSeg Hub 原生临床医学影像智能分割与定量分析工作站")
        title.setStyleSheet("font-size: 19px; font-weight: 700; color: #eef5ff; border: none;")
        desc = QLabel(
            "集成 TotalSegmentator v2 · CADS (167 结构) · MONAI / VISTA3D · 通用 nnU-Net v2\n"
            "请拖入或导入 NIfTI (.nii/.nii.gz) / NRRD / MHA / DICOM 文件夹。\n"
            "支持物理比例 MPR 十字线联动、悬停 HU/器官名、交互式 3D 视图、STL 网格与 HTML 报告导出。"
        )
        desc.setAlignment(Qt.AlignCenter)
        desc.setStyleSheet("font-size: 13px; color: #94a8c4; border: none;")
        lay.addWidget(title, alignment=Qt.AlignCenter)
        lay.addWidget(desc, alignment=Qt.AlignCenter)
        return page

    def _build_mpr_page(self) -> QWidget:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)

        self.vp_axial = SliceViewport("Axial · 轴位", "#4ecdc4")
        self.vp_coronal = SliceViewport("Coronal · 冠状位", "#f4a261")
        self.vp_sagittal = SliceViewport("Sagittal · 矢状位", "#74b9ff")

        self.vp_axial.slice_changed.connect(self._on_axial_slider)
        self.vp_coronal.slice_changed.connect(self._on_coronal_slider)
        self.vp_sagittal.slice_changed.connect(self._on_sagittal_slider)

        self.vp_axial.cursor_clicked.connect(lambda u, v: self._on_plane_click("axial", u, v))
        self.vp_coronal.cursor_clicked.connect(lambda u, v: self._on_plane_click("coronal", u, v))
        self.vp_sagittal.cursor_clicked.connect(lambda u, v: self._on_plane_click("sagittal", u, v))

        self.vp_axial.cursor_hovered.connect(lambda u, v: self._on_plane_hover("axial", u, v))
        self.vp_coronal.cursor_hovered.connect(lambda u, v: self._on_plane_hover("coronal", u, v))
        self.vp_sagittal.cursor_hovered.connect(lambda u, v: self._on_plane_hover("sagittal", u, v))

        self.vp_axial.wl_dragged.connect(self._on_wl_drag)
        self.vp_coronal.wl_dragged.connect(self._on_wl_drag)
        self.vp_sagittal.wl_dragged.connect(self._on_wl_drag)

        # 4th quadrant: tabbed 3D interactive view + volume metadata
        self.quad4_tabs = QTabWidget()
        self.viewer_3d = Volume3DWidget()
        self.quad4_tabs.addTab(self.viewer_3d, "3D 交互视图")

        meta_panel = QFrame()
        meta_panel.setStyleSheet("QFrame { background-color: #0a0e16; border: none; }")
        q_lay = QVBoxLayout(meta_panel)
        q_lay.setContentsMargins(12, 10, 12, 10)
        q_title = QLabel("3D 体数据与分割概览")
        q_title.setStyleSheet("color: #a29bfe; font-weight: 700; font-size: 13px;")
        self.lbl_vol_meta = QLabel("尚未加载体数据")
        self.lbl_vol_meta.setWordWrap(True)
        self.lbl_vol_meta.setStyleSheet("color: #c2d1e6; font-size: 12.5px;")
        q_lay.addWidget(q_title)
        q_lay.addWidget(self.lbl_vol_meta)
        q_lay.addStretch()
        self.quad4_tabs.addTab(meta_panel, "体数据概览")

        grid.addWidget(self.vp_axial, 0, 0)
        grid.addWidget(self.vp_coronal, 0, 1)
        grid.addWidget(self.vp_sagittal, 1, 0)
        grid.addWidget(self.quad4_tabs, 1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        return page

    def load_image(self, nifti_path: Path, wl_center: Optional[float] = None, wl_width: Optional[float] = None) -> None:
        img = nib.as_closest_canonical(nib.load(str(nifti_path)))
        data = img.get_fdata(dtype=np.float32)
        if data.ndim == 4:
            data = data[..., 0]
        self.volume = data
        self.mask = None
        self.mask_path = None
        self.visible_labels = None
        self.label_map = {}
        self.affine = img.affine
        z = img.header.get_zooms()[:3]
        self.zooms = (float(z[0]), float(z[1]), float(z[2]))

        # Physical aspect ratio after np.rot90:
        # rot90(arr[a, b]) has rows along descending b and cols along ascending a -> H/W = zoom_b / zoom_a
        self.vp_axial.set_aspect_hw(self.zooms[1] / max(self.zooms[0], 1e-3))
        self.vp_coronal.set_aspect_hw(self.zooms[2] / max(self.zooms[0], 1e-3))
        self.vp_sagittal.set_aspect_hw(self.zooms[2] / max(self.zooms[1], 1e-3))

        nx, ny, nz = self.volume.shape
        self.current_xyz = (nx // 2, ny // 2, nz // 2)
        self.vp_axial.set_range(nz, nz // 2)
        self.vp_coronal.set_range(ny, ny // 2)
        self.vp_sagittal.set_range(nx, nx // 2)

        if wl_center is not None and wl_width is not None:
            self.wl_center, self.wl_width = float(wl_center), max(1.0, float(wl_width))
        else:
            p02, p98 = float(np.percentile(self.volume, 2)), float(np.percentile(self.volume, 98))
            if p02 < -300:
                self.wl_center, self.wl_width = 40.0, 400.0
            else:
                self.wl_center = (p02 + p98) / 2.0
                self.wl_width = max(1.0, p98 - p02)

        self._update_meta_text(Path(nifti_path).name, mask_name=None, n_labels=0)
        self.viewer_3d.set_data(self.volume, None, None, None)
        self.stack.setCurrentWidget(self.mpr_page)
        self.render_all()

    def load_mask(self, mask_path: Path, label_map: Optional[Dict[int, Dict[str, str]]] = None) -> None:
        mask_img = nib.as_closest_canonical(nib.load(str(mask_path)))
        mdata = np.rint(mask_img.get_fdata()).astype(np.int32)
        if mdata.ndim == 4:
            mdata = mdata[..., 0]
        self.mask = mdata
        self.mask_path = Path(mask_path)
        if label_map is not None:
            self.label_map = {int(k): v for k, v in label_map.items()}
        self.visible_labels = None

        labels = [int(x) for x in np.unique(self.mask) if int(x) > 0]
        if self.volume is not None:
            self._update_meta_text(None, mask_name=Path(mask_path).name, n_labels=len(labels))
            self.viewer_3d.set_data(self.volume, self.mask, self.mask_path, self.visible_labels)
            self.render_all()

    def set_visible_labels(self, labels: Optional[Set[int]]) -> None:
        self.visible_labels = labels
        self.viewer_3d.set_visible_labels(labels)
        if self.volume is not None:
            self.render_all()

    def jump_to_voxel(self, x: int, y: int, z: int) -> None:
        if self.volume is None:
            return
        nx, ny, nz = self.volume.shape
        cx = max(0, min(nx - 1, int(x)))
        cy = max(0, min(ny - 1, int(y)))
        cz = max(0, min(nz - 1, int(z)))
        self.current_xyz = (cx, cy, cz)
        self.vp_sagittal.set_slice_silent(cx)
        self.vp_coronal.set_slice_silent(cy)
        self.vp_axial.set_slice_silent(cz)
        self.render_all()

    def reset_view(self) -> None:
        for vp in (self.vp_axial, self.vp_coronal, self.vp_sagittal):
            vp._zoom_factor = 1.0
        if self.volume is not None:
            nx, ny, nz = self.volume.shape
            self.jump_to_voxel(nx // 2, ny // 2, nz // 2)

    def _update_meta_text(self, img_name: Optional[str], mask_name: Optional[str], n_labels: int) -> None:
        if self.volume is None:
            return
        nx, ny, nz = self.volume.shape
        lines = []
        if img_name:
            lines.append(f"影像文件：{img_name}")
        lines.extend(
            [
                f"矩阵尺寸：{nx} × {ny} × {nz}",
                f"体素间距：{self.zooms[0]:.2f} × {self.zooms[1]:.2f} × {self.zooms[2]:.2f} mm",
                f"当前窗位/窗宽：L {self.wl_center:.0f} / W {self.wl_width:.0f}",
                f"灰度范围：[{float(np.min(self.volume)):.1f}, {float(np.max(self.volume)):.1f}]",
            ]
        )
        if mask_name:
            lines.append(f"分割掩膜：{mask_name}（检出 {n_labels} 个解剖标签）")
        self.lbl_vol_meta.setText("\n".join(lines))

    def set_window_level(self, center: float, width: float) -> None:
        self.wl_center = float(center)
        self.wl_width = max(1.0, float(width))
        if self.volume is not None:
            self.render_all()

    def _on_wl_drag(self, d_width: float, d_center: float) -> None:
        if self.volume is None:
            return
        self.wl_width = max(10.0, self.wl_width + d_width)
        self.wl_center = self.wl_center + d_center
        self.lbl_readout.setText(f"窗位/窗宽调整: L {self.wl_center:.0f} / W {self.wl_width:.0f}")
        self.render_all()

    def _on_opacity_changed(self, value: int) -> None:
        self.mask_opacity = value / 100.0
        self.lbl_opacity.setText(f"{value}%")
        if self.volume is not None:
            self.render_all()

    def _uv_to_xyz(self, plane: str, u: float, v: float) -> Tuple[int, int, int]:
        assert self.volume is not None
        nx, ny, nz = self.volume.shape
        cx, cy, cz = self.current_xyz
        # After rot90(M): row_idx = int(v * (M.shape[1] - 1)), col_idx = int(u * (M.shape[0] - 1))
        # And M_rot[r, c] = M[c, M.shape[1] - 1 - r]
        if plane == "axial":
            x = int(round(u * (nx - 1)))
            y = int(round((1.0 - v) * (ny - 1)))
            return max(0, min(nx - 1, x)), max(0, min(ny - 1, y)), cz
        if plane == "coronal":
            x = int(round(u * (nx - 1)))
            z = int(round((1.0 - v) * (nz - 1)))
            return max(0, min(nx - 1, x)), cy, max(0, min(nz - 1, z))
        # sagittal
        y = int(round(u * (ny - 1)))
        z = int(round((1.0 - v) * (nz - 1)))
        return cx, max(0, min(ny - 1, y)), max(0, min(nz - 1, z))

    def _on_plane_click(self, plane: str, u: float, v: float) -> None:
        if self.volume is None:
            return
        x, y, z = self._uv_to_xyz(plane, u, v)
        self.jump_to_voxel(x, y, z)

    def _on_plane_hover(self, plane: str, u: float, v: float) -> None:
        if self.volume is None:
            return
        x, y, z = self._uv_to_xyz(plane, u, v)
        val = float(self.volume[x, y, z])
        mm = self.affine[:3, :3] @ np.array([x, y, z], dtype=np.float64) + self.affine[:3, 3]
        organ_txt = ""
        if self.mask is not None and self.mask.shape == self.volume.shape:
            lbl = int(self.mask[x, y, z])
            if lbl > 0:
                info = self.label_map.get(lbl)
                if isinstance(info, dict):
                    organ_txt = f" | 标签 #{lbl}: {info.get('zh', '')} ({info.get('en', '')})"
                else:
                    organ_txt = f" | 标签 #{lbl}"
        self.lbl_readout.setText(
            f"体素 ({x}, {y}, {z}) | 物理坐标 ({mm[0]:.1f}, {mm[1]:.1f}, {mm[2]:.1f}) mm | "
            f"强度/HU: {val:.1f} | L {self.wl_center:.0f} / W {self.wl_width:.0f}{organ_txt}"
        )

    def _on_axial_slider(self, idx: int) -> None:
        self.current_xyz = (self.current_xyz[0], self.current_xyz[1], int(idx))
        self.render_all()

    def _on_coronal_slider(self, idx: int) -> None:
        self.current_xyz = (self.current_xyz[0], int(idx), self.current_xyz[2])
        self.render_all()

    def _on_sagittal_slider(self, idx: int) -> None:
        self.current_xyz = (int(idx), self.current_xyz[1], self.current_xyz[2])
        self.render_all()

    def _compose_slice(self, img_2d: np.ndarray, mask_2d: Optional[np.ndarray]) -> np.ndarray:
        low = self.wl_center - self.wl_width / 2.0
        high = self.wl_center + self.wl_width / 2.0
        norm = np.clip((img_2d - low) / max(high - low, 1e-3), 0.0, 1.0)
        gray = (norm * 255.0).astype(np.uint8)
        rgb = np.stack([gray, gray, gray], axis=-1)

        if mask_2d is not None and self.mask_opacity > 0 and mask_2d.shape == img_2d.shape:
            if self.visible_labels is not None:
                fg = (mask_2d > 0) & np.isin(mask_2d, list(self.visible_labels))
            else:
                fg = mask_2d > 0
            if np.any(fg):
                colors = LABEL_LUT[label_ids_to_lut_indices(mask_2d[fg])]
                alpha = self.mask_opacity
                blended = (1.0 - alpha) * rgb[fg].astype(np.float32) + alpha * colors.astype(np.float32)
                rgb[fg] = np.clip(blended, 0, 255).astype(np.uint8)
        return rgb

    def render_all(self) -> None:
        if self.volume is None:
            return
        nx, ny, nz = self.volume.shape
        cx, cy, cz = self.current_xyz
        cx = max(0, min(nx - 1, cx))
        cy = max(0, min(ny - 1, cy))
        cz = max(0, min(nz - 1, cz))

        self.vp_axial.set_crosshair(cx / max(1, nx - 1), 1.0 - cy / max(1, ny - 1))
        self.vp_coronal.set_crosshair(cx / max(1, nx - 1), 1.0 - cz / max(1, nz - 1))
        self.vp_sagittal.set_crosshair(cy / max(1, ny - 1), 1.0 - cz / max(1, nz - 1))

        same_shape = self.mask is not None and self.mask.shape == self.volume.shape
        m_ax = np.rot90(self.mask[:, :, cz]) if same_shape else None
        m_co = np.rot90(self.mask[:, cy, :]) if same_shape else None
        m_sa = np.rot90(self.mask[cx, :, :]) if same_shape else None

        self.vp_axial.display_rgb(self._compose_slice(np.rot90(self.volume[:, :, cz]), m_ax))
        self.vp_coronal.display_rgb(self._compose_slice(np.rot90(self.volume[:, cy, :]), m_co))
        self.vp_sagittal.display_rgb(self._compose_slice(np.rot90(self.volume[cx, :, :]), m_sa))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.volume is not None:
            self.render_all()
