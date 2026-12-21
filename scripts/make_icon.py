"""
Generate multi-resolution Windows icon (assets/icon.ico) from the Blender 3D
rendered assets/icon.png (rounded-square alpha mask for crisp edges), or fall
back to assets/icon.svg if icon.png is absent.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _apply_rounded_alpha(img, radius_ratio: float = 0.21):
    from PIL import Image, ImageDraw

    rgba = img.convert("RGBA")
    w, h = rgba.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    r = int(min(w, h) * radius_ratio)
    draw.rounded_rectangle([0, 0, w - 1, h - 1], radius=r, fill=255)
    rgba.putalpha(mask)
    return rgba


def generate_ico_from_png(png_path: Path, ico_path: Path, sizes=(16, 32, 48, 64, 128, 256)) -> Path:
    from PIL import Image

    src = Image.open(png_path).convert("RGBA")
    # Center-crop to square if needed
    w, h = src.size
    if w != h:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        src = src.crop((left, top, left + side, top + side))

    base = _apply_rounded_alpha(src.resize((512, 512), Image.Resampling.LANCZOS))
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    pil_sizes = [base.resize((s, s), Image.Resampling.LANCZOS) for s in sizes]
    pil_sizes[-1].save(str(ico_path), format="ICO", sizes=[(s, s) for s in sizes])

    # Sync copy to frontend/assets/icon.png for topbar logo
    fe_assets = PROJECT_ROOT / "frontend" / "assets"
    fe_assets.mkdir(parents=True, exist_ok=True)
    shutil.copy2(png_path, fe_assets / "icon.png")
    return ico_path


def generate_ico(svg_path: Path, ico_path: Path, sizes=(16, 32, 48, 64, 128, 256)) -> Path:
    png_path = PROJECT_ROOT / "assets" / "icon.png"
    if png_path.exists():
        return generate_ico_from_png(png_path, ico_path, sizes=sizes)

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import io
    from PIL import Image
    from PySide6.QtCore import QBuffer, QIODevice, Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    renderer = QSvgRenderer(str(svg_path))
    pil_images = []
    for sz in sizes:
        img = QImage(sz, sz, QImage.Format_ARGB32)
        img.fill(Qt.transparent)
        painter = QPainter(img)
        renderer.render(painter)
        painter.end()
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        img.save(buf, "PNG")
        raw = bytes(buf.data())
        buf.close()
        pil_images.append(Image.open(io.BytesIO(raw)).convert("RGBA"))

    ico_path.parent.mkdir(parents=True, exist_ok=True)
    pil_images[-1].save(str(ico_path), format="ICO", sizes=[(im.width, im.height) for im in pil_images])
    return ico_path


def main() -> int:
    out = generate_ico(PROJECT_ROOT / "assets" / "icon.svg", PROJECT_ROOT / "assets" / "icon.ico")
    print(f"Generated icon: {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
