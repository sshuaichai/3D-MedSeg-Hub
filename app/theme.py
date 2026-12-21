DARK_WORKSTATION_QSS = """
QMainWindow, QDialog {
    background-color: #12161f;
    color: #e6edf7;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}

QMenuBar {
    background-color: #171d29;
    color: #dbe4f3;
    border-bottom: 1px solid #263145;
    padding: 2px 6px;
}
QMenuBar::item:selected {
    background-color: #25334a;
    border-radius: 4px;
}
QMenu {
    background-color: #1a2230;
    color: #e6edf7;
    border: 1px solid #2c3a52;
    padding: 4px;
}
QMenu::item {
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: #2c4c5b;
    color: #ffffff;
}

QToolBar {
    background-color: #171d29;
    border-bottom: 1px solid #263145;
    spacing: 6px;
    padding: 5px 8px;
}
QToolButton {
    background-color: #202a3c;
    color: #e6edf7;
    border: 1px solid #2d3c56;
    border-radius: 6px;
    padding: 5px 10px;
    font-weight: 500;
}
QToolButton:hover {
    background-color: #293850;
    border-color: #4ecdc4;
}
QToolButton:pressed {
    background-color: #1a2433;
}

QDockWidget {
    color: #dbe4f3;
    titlebar-close-icon: none;
    font-weight: 600;
}
QDockWidget::title {
    background-color: #1a2231;
    padding: 7px 10px;
    border: 1px solid #263145;
    border-bottom: none;
}

QGroupBox {
    background-color: #171e2b;
    border: 1px solid #263145;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #8fd3e8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QListWidget {
    background-color: #0e131b;
    color: #eef4fc;
    border: 1px solid #2b3952;
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: #2d8a8a;
}
QLineEdit:focus, QComboBox:focus, QListWidget:focus {
    border-color: #4ecdc4;
}

QPushButton {
    background-color: #222e42;
    color: #e6edf7;
    border: 1px solid #324461;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #2b3b54;
    border-color: #4ecdc4;
}
QPushButton:disabled {
    background-color: #181f2c;
    color: #63738c;
    border-color: #232d40;
}
QPushButton#PrimaryButton {
    background-color: #2ea89f;
    color: #06181a;
    border: none;
    padding: 9px 14px;
    font-size: 13.5px;
}
QPushButton#PrimaryButton:hover {
    background-color: #4ecdc4;
}
QPushButton#WarmButton {
    background-color: #d9823b;
    color: #1b0e04;
    border: none;
}
QPushButton#WarmButton:hover {
    background-color: #f4a261;
}

QTableWidget {
    background-color: #0e131b;
    alternate-background-color: #141c28;
    color: #e6edf7;
    gridline-color: #222e42;
    border: 1px solid #263145;
    border-radius: 6px;
}
QHeaderView::section {
    background-color: #1b2434;
    color: #a6bbd6;
    padding: 6px;
    border: none;
    border-right: 1px solid #263145;
    border-bottom: 1px solid #263145;
    font-weight: 600;
}

QProgressBar {
    background-color: #0e131b;
    border: 1px solid #2b3952;
    border-radius: 6px;
    text-align: center;
    color: #ffffff;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #4ecdc4;
    border-radius: 5px;
}

QStatusBar {
    background-color: #171d29;
    color: #9bb0cb;
    border-top: 1px solid #263145;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #233046;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #4ecdc4;
    width: 14px;
    margin: -4px 0;
    border-radius: 7px;
}

QCheckBox {
    spacing: 6px;
    color: #d5e1f2;
}

QTabWidget::pane {
    border: 1px solid #263145;
    border-radius: 6px;
    background-color: #141b27;
}
QTabBar::tab {
    background-color: #1a2231;
    color: #9bb0cb;
    border: 1px solid #263145;
    border-bottom: none;
    padding: 6px 12px;
    margin-right: 2px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #243348;
    color: #4ecdc4;
}
QTabBar::tab:hover {
    color: #e6edf7;
}
QPushButton#DangerButton {
    background-color: #7f2d2d;
    color: #ffe4e4;
    border: 1px solid #a83c3c;
}
QPushButton#DangerButton:hover {
    background-color: #a83c3c;
}
"""
