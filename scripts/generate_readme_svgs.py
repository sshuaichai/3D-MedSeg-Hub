"""Generate 10 Nature / RSNA Radiology editorial SVGs (light + dark adaptive pairs)
with uniform 8px architectural gutters AND 3 equal-aspect Nature-style Fig. 2 panels
(`a`, `b`, `c`) for 3D MedSeg Hub's GitHub README.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "readme"

THEMES = {
    "light": {
        "canvas": "#FFFFFF",
        "ink": "#17232D",
        "secondary": "#52616D",
        "crimson": "#941D35",
        "hairline": "#CDD5DA",
        "card_bg": "#F7F8F8",
        "primary_bg": "#941D35",
        "primary_ink": "#FFFFFF",
        "primary_sub": "#F5D7DE",
        "primary_num": "#F0BEC9",
    },
    "dark": {
        "canvas": "#0D1117",
        "ink": "#F0F3F6",
        "secondary": "#A8B5C1",
        "crimson": "#FF94A6",
        "hairline": "#394550",
        "card_bg": "#161D25",
        "primary_bg": "#FF94A6",
        "primary_ink": "#17232D",
        "primary_sub": "#3B1B24",
        "primary_num": "#4F1D2A",
    },
}

SERIF = "Georgia, 'Times New Roman', 'Songti SC', serif"
SANS = "'Helvetica Neue', Arial, 'PingFang SC', 'Noto Sans SC', 'Microsoft YaHei', sans-serif"


def render_masthead(mode: str) -> str:
    t = THEMES[mode]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="960" height="148" viewBox="0 0 960 148" role="img" aria-label="3D MedSeg Hub — 三维医学影像分割与可视化">
  <rect width="960" height="148" fill="{t['canvas']}" />
  <rect x="0" y="0" width="960" height="3" fill="{t['crimson']}" />
  <g stroke="{t['hairline']}" stroke-width="1">
    <line x1="0" y1="147.5" x2="960" y2="147.5" />
    <line x1="946" y1="22" x2="958" y2="22" />
    <line x1="952" y1="16" x2="952" y2="28" />
  </g>
  <text x="936" y="26" text-anchor="end" font-family="{SANS}" font-size="11.5" font-weight="600" letter-spacing="2.4" fill="{t['crimson']}">MEDICAL IMAGING</text>
  <text x="936" y="45" text-anchor="end" font-family="{SANS}" font-size="11" font-weight="400" letter-spacing="1.4" fill="{t['secondary']}">VOL. 3.0 · WINDOWS x64 · ≤8 GB VRAM</text>
  <text x="0" y="84" font-family="{SERIF}" font-size="64" font-weight="700" letter-spacing="-1.6" fill="{t['ink']}">3D MedSeg Hub</text>
  <text x="2" y="122" font-family="{SANS}" font-size="19" font-weight="400" letter-spacing="0.8" fill="{t['secondary']}">三维医学影像分割与可视化</text>
  <text x="958" y="122" text-anchor="end" font-family="{SANS}" font-size="13" font-weight="500" letter-spacing="0.6" fill="{t['secondary']}">75 Public Models · CT / MRI / US</text>
</svg>
"""


def _arrow_svg(kind: str, color: str) -> str:
    if kind == "down":
        return (
            f'<g stroke="{color}" stroke-width="1.8" stroke-linecap="square" stroke-linejoin="miter" fill="none">'
            f'<line x1="430" y1="38" x2="430" y2="68" />'
            f'<polyline points="421,59 430,68 439,59" />'
            f"</g>"
        )
    return (
        f'<g stroke="{color}" stroke-width="1.8" stroke-linecap="square" stroke-linejoin="miter" fill="none">'
        f'<line x1="420" y1="64" x2="440" y2="44" />'
        f'<polyline points="426,44 440,44 440,58" />'
        f"</g>"
    )


def render_card(
    mode: str,
    num: str,
    title: str,
    meta: str,
    arrow: str,
    is_primary: bool = False,
    bottom_gutter: int = 0,
) -> str:
    t = THEMES[mode]
    bg = t["primary_bg"] if is_primary else t["card_bg"]
    border = t["primary_bg"] if is_primary else t["hairline"]
    num_col = t["primary_num"] if is_primary else t["crimson"]
    title_col = t["primary_ink"] if is_primary else t["ink"]
    meta_col = t["primary_sub"] if is_primary else t["secondary"]
    arr_col = t["primary_ink"] if is_primary else t["crimson"]
    aria = escape(f"{title} — {meta}")
    total_h = 108 + bottom_gutter

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="468" height="{total_h}" viewBox="0 0 468 {total_h}" role="img" aria-label="{aria}">
  <rect x="0.5" y="0.5" width="467" height="107" fill="{bg}" stroke="{border}" stroke-width="1" />
  <text x="24" y="28" font-family="{SANS}" font-size="11.5" font-weight="600" letter-spacing="1.6" fill="{num_col}">{escape(num)}</text>
  <text x="24" y="61" font-family="{SANS}" font-size="22" font-weight="600" letter-spacing="0.2" fill="{title_col}">{escape(title)}</text>
  <text x="24" y="86" font-family="{SANS}" font-size="12" font-weight="500" letter-spacing="1.1" fill="{meta_col}">{escape(meta)}</text>
  {_arrow_svg(arrow, arr_col)}
</svg>
"""


def _load_bold_font(size: int):
    for fp in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/consolab.ttf"):
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def generate_fig2_panels() -> None:
    """Normalize Fig. 2 CT / MRI / US panels onto identical 520x440 darkroom canvases
    without distorting anatomical aspect ratios, stamped with Nature-style bold lowercase a / b / c.
    """
    specs = [
        ("fig2_a_ct.png",  "a", "CT · KiTS23",  ROOT / "assets" / "public_samples" / "public_ct_kits23_3d.png"),
        ("fig2_b_mri.png", "b", "MRI · BraTS",  ROOT / "assets" / "public_samples" / "public_mri_brats_3d.png"),
        ("fig2_c_us.png",  "c", "US · CAMUS",   ROOT / "assets" / "public_samples" / "public_us_camus_cardiac_fusion.png"),
    ]
    W, H = 520, 440
    PAD = 18
    font_letter = _load_bold_font(26)
    font_tag = _load_bold_font(13)

    for out_name, letter, tag, src_p in specs:
        im = Image.open(src_p).convert("RGB")
        # Preserve exact anatomical aspect ratio via letterbox fit
        avail_w = W - PAD * 2
        avail_h = H - PAD * 2 - 14
        scale = min(avail_w / im.width, avail_h / im.height)
        nw = max(1, int(round(im.width * scale)))
        nh = max(1, int(round(im.height * scale)))
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (W, H), (10, 15, 20))
        ox = (W - nw) // 2
        oy = (H - nh) // 2 + 6
        canvas.paste(resized, (ox, oy))

        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, W - 1, H - 1], outline=(42, 54, 66), width=1)
        # Nature-style bold lowercase panel letter top-left + subtle modality stamp top-right
        draw.text((16, 10), letter, fill=(242, 246, 250), font=font_letter)
        bbox = draw.textbbox((0, 0), tag, font=font_tag)
        tw = bbox[2] - bbox[0]
        draw.text((W - tw - 16, 16), tag, fill=(162, 178, 192), font=font_tag)

        canvas.save(OUT_DIR / out_name, optimize=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Row 1 carries exact 8px bottom gutter matching horizontal ~8px gap for uniform 2x2 grid
    cards = [
        ("install", "01", "下载 Windows 安装包", "ONE-CLICK INSTALLER · v3.0.0 · 469.7 MB", "down", True,  8),
        ("atlas",   "02", "在线三维交互演示",     "INTERACTIVE DOCUMENTATION · WebGL2",    "ne",   False, 8),
        ("weights", "03", "核心适配权重",         "ADAPTED WEIGHTS · 5 MODELS",            "down", False, 0),
        ("mirror",  "04", "公开权重备份",         "PUBLIC MIRROR · 22 MODELS",             "ne",   False, 0),
    ]

    written = 0
    for mode in ("light", "dark"):
        (OUT_DIR / f"masthead-{mode}.svg").write_text(render_masthead(mode), encoding="utf-8")
        written += 1
        for slug, num, title, meta, arrow, is_primary, gutter in cards:
            svg = render_card(mode, num, title, meta, arrow, is_primary=is_primary, bottom_gutter=gutter)
            (OUT_DIR / f"{slug}-{mode}.svg").write_text(svg, encoding="utf-8")
            written += 1

    generate_fig2_panels()
    print(f"GENERATED_README_SVGS={written} + 3 normalized Fig.2 panels in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
