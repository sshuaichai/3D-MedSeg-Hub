"""
Desktop Shortcut Mode Picker & Synchronizer Dialog for 3D MedSeg Hub.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)


class ShortcutSyncDialog(QDialog):
    """Lets users pick the preferred startup version and sync `<Desktop>\\3D MedSeg Hub.lnk`."""

    def __init__(self, project_root: Path, app_config: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.project_root = Path(project_root).resolve()
        self.app_config = app_config

        self.setWindowTitle("同步桌面启动快捷方式 — 3D MedSeg Hub")
        self.resize(560, 380)

        from sync_shortcut import LAUNCH_MODES, get_desktop_dir, read_shortcut_info

        root = QVBoxLayout(self)
        root.setSpacing(10)

        desk = get_desktop_dir()
        name = str((self.app_config.get("launcher") or {}).get("shortcut_name", "3D MedSeg Hub"))
        cur = read_shortcut_info(shortcut_name=name, desktop_dir=desk)

        info_box = QGroupBox("当前桌面快捷方式状态")
        il = QVBoxLayout(info_box)
        st_txt = f"桌面路径：{desk}\n快捷方式名：{name}.lnk\n"
        if cur.get("exists"):
            st_txt += f"状态：已存在\n当前目标：{cur.get('target', '-')} {cur.get('arguments', '')}"
        else:
            st_txt += "状态：尚未创建桌面快捷方式"
        self.lbl_status = QLabel(st_txt)
        self.lbl_status.setWordWrap(True)
        il.addWidget(self.lbl_status)
        root.addWidget(info_box)

        pick_box = QGroupBox("选择同步到桌面的启动版本")
        pl = QVBoxLayout(pick_box)
        self.btn_group = QButtonGroup(self)
        self.radios: Dict[str, QRadioButton] = {}
        selected_mode = str((self.app_config.get("launcher") or {}).get("selected_mode", "standalone_exe"))

        for mode_key, meta in LAUNCH_MODES.items():
            rb = QRadioButton(meta["label"])
            rb.setStyleSheet("font-weight: 600;")
            if mode_key == selected_mode:
                rb.setChecked(True)
            desc = QLabel(meta["description"])
            desc.setWordWrap(True)
            desc.setStyleSheet("color: #9bb0cb; font-size: 11.5px; margin-left: 22px; margin-bottom: 6px;")
            self.btn_group.addButton(rb)
            self.radios[mode_key] = rb
            pl.addWidget(rb)
            pl.addWidget(desc)
        root.addWidget(pick_box)

        hb = QHBoxLayout()
        btn_sync = QPushButton("一键创建 / 同步桌面快捷方式")
        btn_sync.setObjectName("PrimaryButton")
        btn_sync.clicked.connect(self._on_sync)
        btn_rm = QPushButton("移除桌面快捷方式")
        btn_rm.clicked.connect(self._on_remove)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.accept)
        hb.addWidget(btn_sync)
        hb.addWidget(btn_rm)
        hb.addStretch()
        hb.addWidget(btn_close)
        root.addLayout(hb)

    def _selected_mode(self) -> str:
        for k, rb in self.radios.items():
            if rb.isChecked():
                return k
        return "standalone_exe"

    def _on_sync(self) -> None:
        from sync_shortcut import sync_desktop_shortcut

        mode = self._selected_mode()
        name = str((self.app_config.get("launcher") or {}).get("shortcut_name", "3D MedSeg Hub"))
        try:
            res = sync_desktop_shortcut(self.project_root, mode=mode, shortcut_name=name, update_config=True)
            self.app_config.setdefault("launcher", {})
            self.app_config["launcher"]["selected_mode"] = mode
            self.lbl_status.setText(
                f"状态：已同步！\n文件：{res['shortcut_path']}\n目标：{res['target']} {res['arguments']}"
            )
            QMessageBox.information(
                self, "同步成功", f"桌面快捷方式已创建/更新：\n{res['shortcut_path']}\n目标：{res['target']} {res['arguments']}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "同步失败", str(exc))

    def _on_remove(self) -> None:
        from sync_shortcut import remove_desktop_shortcut

        name = str((self.app_config.get("launcher") or {}).get("shortcut_name", "3D MedSeg Hub"))
        try:
            res = remove_desktop_shortcut(shortcut_name=name)
            self.lbl_status.setText(f"状态：{'已移除' if res['removed'] else '不存在'}\n路径：{res['shortcut_path']}")
        except Exception as exc:
            QMessageBox.warning(self, "移除失败", str(exc))
