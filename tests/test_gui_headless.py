from __future__ import annotations

import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_gui_headless_smoke(tmp_path: Path):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app_dir = str(PROJECT_ROOT / "app")
    backend_dir = str(PROJECT_ROOT / "backend")
    for p in (app_dir, backend_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    from PySide6.QtWidgets import QApplication
    from main_window import MedSegMainWindow
    from model_hub_dialog import ModelHubDialog
    from settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    win = MedSegMainWindow(project_root=PROJECT_ROOT)
    assert win.engine_combo.count() == 4
    assert win.preset_list.count() >= 8

    # Create synthetic NIfTI + mask and load into viewer + 3D quadrant
    img_p = tmp_path / "gui_ct.nii.gz"
    msk_p = tmp_path / "gui_mask.nii.gz"
    nib.save(nib.Nifti1Image(np.full((24, 24, 20), -200.0, dtype=np.float32), np.diag([1.5, 1.5, 2.0, 1.0])), str(img_p))
    m = np.zeros((24, 24, 20), dtype=np.uint16)
    m[6:14, 6:14, 6:14] = 5
    m[15:20, 10:18, 4:10] = 255  # verify high label works cleanly
    nib.save(nib.Nifti1Image(m, np.diag([1.5, 1.5, 2.0, 1.0])), str(msk_p))

    win.viewer.load_image(img_p)
    win.viewer.load_mask(msk_p, label_map={5: {"key": "liver", "en": "liver", "zh": "肝脏"}})
    win.viewer.jump_to_voxel(10, 10, 10)
    win.viewer._on_plane_hover("axial", 0.5, 0.5)
    win.viewer.viewer_3d.set_camera(45, 20)
    win.viewer.set_visible_labels({5})
    assert win.viewer.volume is not None
    assert win.viewer.mask is not None

    # Open dialogs cleanly
    hub = ModelHubDialog(win.weight_manager, host_vram_gb=8.0, parent=win)
    assert hub.table.rowCount() >= 20
    hub.close()

    settings = SettingsDialog(PROJECT_ROOT, win.app_config, parent=win)
    assert len(settings.engine_edits) == 4
    settings.close()

    win.close()
    app.processEvents()
