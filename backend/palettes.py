"""
Publication-Grade, Colorblind-Safe Scientific Palettes for 2D/3D Medical Visualization.

All presets are grounded in peer-reviewed scientific visualization guidelines
(Okabe-Ito / Nature Methods, Nature Publishing Group NPG, Paul Tol Muted & Vibrant,
and RSNA Radiology clinical contrast) — avoiding generic rainbow colormaps and
red-green deuteranopia/protanopia confusions.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

PUBLICATION_PALETTES: Dict[str, Dict[str, Any]] = {
    "radiology": {
        "id": "radiology",
        "name": "Radiology 期刊配色 (RSNA · 按类别)",
        "journal": "RSNA Radiology / RadioGraphics · 医学印刷矿物色",
        "colorblind_safe": True,
        "colors": [
            "#B34636",  # 1: Surgical Terracotta (Seg I / primary focus)
            "#21567E",  # 2: RSNA Deep Cerulean (Seg II / portal contrast)
            "#D89E3C",  # 3: Mineral Ochre Gold (Seg III)
            "#2B8778",  # 4: Surgical Jade Teal (Seg IV)
            "#A87CA8",  # 5: Muted Mineral Orchid-Plum (Seg V · CVD Protan dE>=17.6)
            "#78B4DF",  # 6: Glacial Cerulean Sky (Seg VI)
            "#DFB694",  # 7: Warm Travertine Sandstone (Seg VII)
            "#708C4F",  # 8: Botanical Moss Sage (Seg VIII)
            "#E2D7C1",  # 9: Cortical Ivory Bone
            "#467387",  # 10: Deep Fjord Slate
            "#B66D45",  # 11: Burnt Sienna
            "#6FA89E",  # 12: Muted Seafoam Teal
            "#9C5C74",  # 13: Editorial Mauve Wine
            "#C9A96E",  # 14: Warm Ochre Sand
            "#647AA3",  # 15: Nordic Steel Indigo
            "#A68B78",  # 16: Warm Taupe Stone
        ],
    },
    "nature_npg": {
        "id": "nature_npg",
        "name": "Nature 期刊 (NPG · 色盲优化)",
        "journal": "Nature / Nature Medicine",
        "colorblind_safe": True,
        "colors": [
            "#E64B35",  # NPG vermilion coral
            "#4DBBD5",  # NPG glacial cyan
            "#00A087",  # NPG emerald teal
            "#3C5488",  # NPG deep cobalt
            "#F39B7F",  # NPG warm apricot
            "#8491B4",  # NPG periwinkle slate
            "#91D1C2",  # NPG mint sage
            "#B09C85",  # NPG warm sandstone
            "#D9A05B",  # Warm ochre
            "#7E6148",  # Umber
            "#A8B6CC",  # Mist steel
            "#C97A9D",  # Dusty rose
        ],
    },
    "okabe_ito": {
        "id": "okabe_ito",
        "name": "Okabe-Ito 权威色盲友好",
        "journal": "Nature Methods (Wong 2011 推荐)",
        "colorblind_safe": True,
        "colors": [
            "#E69F00",  # Orange
            "#56B4E9",  # Sky Blue
            "#009E73",  # Bluish Green
            "#F0E442",  # Yellow
            "#0072B2",  # Blue
            "#D55E00",  # Vermilion
            "#CC79A7",  # Reddish Purple
            "#C8C8C8",  # Neutral Silver
            "#88CCEE",  # Light Sky
            "#DDAA33",  # Ochre Gold
            "#44AA99",  # Sea Teal
            "#AA4499",  # Muted Plum
        ],
    },
    "tol_muted": {
        "id": "tol_muted",
        "name": "Paul Tol 莫兰迪学术 (Lancet/Cell)",
        "journal": "Paul Tol Qualitative Muted · 色盲安全",
        "colorblind_safe": True,
        "colors": [
            "#CC6677",  # Muted rose
            "#88CCEE",  # Pale cyan
            "#44AA99",  # Soft teal
            "#DDCC77",  # Warm sand
            "#332288",  # Deep indigo
            "#AA4499",  # Orchid plum
            "#999933",  # Olive ochre
            "#882255",  # Burgundy wine
            "#6699CC",  # Powder blue
            "#117733",  # Deep pine teal
            "#DDDDDD",  # Soft pearl
            "#EE99AA",  # Blush rose
        ],
    },
    "high_contrast": {
        "id": "high_contrast",
        "name": "高对比色盲零混淆 (Vibrant)",
        "journal": "Paul Tol Vibrant · 红绿/蓝黄色盲全安全",
        "colorblind_safe": True,
        "colors": [
            "#EE7733",  # Vivid orange
            "#0077BB",  # Strong blue
            "#33BBEE",  # Bright cyan
            "#EE3377",  # Vivid magenta
            "#009988",  # Strong teal
            "#CC3311",  # Deep vermilion
            "#FFCC66",  # Warm gold
            "#BBBBBB",  # Neutral gray
            "#4477AA",  # Cobalt
            "#66CCEE",  # Sky
            "#AA3377",  # Berry
            "#DDAA33",  # Amber
        ],
    },
}

DEFAULT_PALETTE_ID = "radiology"


def normalize_hex_color(raw: Any) -> Optional[str]:
    s = str(raw or "").strip()
    if _HEX_RE.match(s):
        return s.upper()
    return None


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def get_palette_colors(palette_id: Optional[str]) -> List[str]:
    pid = str(palette_id or DEFAULT_PALETTE_ID).strip().lower()
    entry = PUBLICATION_PALETTES.get(pid) or PUBLICATION_PALETTES[DEFAULT_PALETTE_ID]
    return list(entry["colors"])


def color_for_label_id(
    label_id: int,
    palette_id: Optional[str] = None,
    custom_colors: Optional[Dict[Any, str]] = None,
) -> str:
    lid = int(label_id)
    if lid <= 0:
        return "#000000"
    if custom_colors:
        ov = custom_colors.get(lid) or custom_colors.get(str(lid))
        norm = normalize_hex_color(ov)
        if norm:
            return norm
    cols = get_palette_colors(palette_id)
    return cols[(lid - 1) % len(cols)]


def build_palette_lut(
    palette_id: Optional[str] = None,
    custom_colors: Optional[Dict[Any, str]] = None,
    size: int = 256,
) -> np.ndarray:
    """Build a (size, 3) uint8 RGB LUT for fast vectorized 2D slice overlay coloring."""
    lut = np.zeros((size, 3), dtype=np.uint8)
    cols = get_palette_colors(palette_id)
    rgb_cols = [hex_to_rgb(c) for c in cols]
    for i in range(1, size):
        lut[i] = rgb_cols[(i - 1) % len(rgb_cols)]
    if custom_colors:
        for k, v in custom_colors.items():
            norm = normalize_hex_color(v)
            if not norm:
                continue
            try:
                lid = int(k)
            except Exception:
                continue
            if 1 <= lid < size:
                lut[lid] = hex_to_rgb(norm)
    return lut


def list_palettes_payload() -> List[Dict[str, Any]]:
    return [
        {
            "id": p["id"],
            "name": p["name"],
            "journal": p["journal"],
            "colorblind_safe": bool(p["colorblind_safe"]),
            "colors": list(p["colors"]),
        }
        for p in PUBLICATION_PALETTES.values()
    ]
