"""Generate Nature / RSNA Radiology editorial SVGs (light + dark adaptive pairs)
strictly using Times New Roman (English/Latin/Numerals) + 宋体 (Chinese) without faux-bold,
high-contrast brass/ink ratios, serif section headers, and luminance-balanced Fig. 2 panels.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "readme"

THEMES = {
    "light": {
        "canvas": "#FFFFFF",
        "ink": "#13201D",
        "secondary": "#384844",
        "accent": "#00665E",
        "crimson": "#941D35",
        "brass": "#7B602E",
        "hairline": "#CFD6D1",
        "card_bg": "#F8F7F3",
        "primary_bg": "#00665E",
        "primary_ink": "#FFFEFB",
        "primary_sub": "#D9F0EB",
        "primary_num": "#BCE4DC",
    },
    "dark": {
        "canvas": "#0D1117",
        "ink": "#EEF3F0",
        "secondary": "#A8BBB5",
        "accent": "#57BCAE",
        "crimson": "#FF94A6",
        "brass": "#DEC592",
        "hairline": "#2B3836",
        "card_bg": "#121E1D",
        "primary_bg": "#57BCAE",
        "primary_ink": "#081716",
        "primary_sub": "#12342F",
        "primary_num": "#0D2B27",
    },
}

SERIF_STACK = "'Times New Roman', 'Songti SC', 'STSong', 'SimSun', '宋体', serif"
LATIN_SERIF = "'Times New Roman', Times, serif"


def render_masthead(mode: str) -> str:
    t = THEMES[mode]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="960" height="132" viewBox="0 0 960 132" role="img" aria-label="3D MedSeg Hub — 三维医学影像分割与电影级重建工作站">
  <rect width="960" height="132" fill="{t['canvas']}" />
  <rect x="0" y="0" width="960" height="2.5" fill="{t['accent']}" />
  <line x1="0" y1="131.5" x2="960" y2="131.5" stroke="{t['hairline']}" stroke-width="1" />
  <text x="958" y="27" text-anchor="end" font-family="{LATIN_SERIF}" font-size="14" font-style="italic" letter-spacing="1.0" fill="{t['crimson']}">Medical Imaging Atlas · Vol. 3.0</text>
  <text x="958" y="47" text-anchor="end" font-family="{LATIN_SERIF}" font-size="13" letter-spacing="0.7" fill="{t['secondary']}">Windows x64 · 75 Public Models · ≤8 GB VRAM</text>
  <text x="0" y="75" font-family="{LATIN_SERIF}" font-size="56" font-weight="400" font-style="italic" letter-spacing="-1.2" fill="{t['ink']}">3D MedSeg Hub</text>
  <text x="2" y="110" font-family="{SERIF_STACK}" font-size="20" font-weight="400" letter-spacing="1.1" fill="{t['secondary']}">三维医学影像分割与电影级重建工作站</text>
  <text x="958" y="110" text-anchor="end" font-family="{LATIN_SERIF}" font-size="15.5" font-style="italic" fill="{t['brass']}">CT · MRI · Ultrasound</text>
</svg>
"""


def render_cover_note(mode: str) -> str:
    """Compact right-hand 42% editorial monograph card paired beside demo_3d_turntable.gif."""
    t = THEMES[mode]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="420" height="266" viewBox="0 0 420 266" role="img" aria-label="Fig. 1 立体解剖重建摘要">
  <rect x="0.5" y="0.5" width="419" height="265" fill="{t['card_bg']}" stroke="{t['hairline']}" stroke-width="1" />
  <text x="24" y="34" font-family="{LATIN_SERIF}" font-size="16" font-style="italic" fill="{t['crimson']}">Fig. 1</text>
  <line x1="74" y1="29" x2="120" y2="29" stroke="{t['brass']}" stroke-width="1" />
  <text x="130" y="34" font-family="{SERIF_STACK}" font-size="16" font-weight="400" fill="{t['secondary']}">立体解剖重建</text>

  <text x="24" y="72" font-family="{SERIF_STACK}" font-size="25" font-weight="400" letter-spacing="0.7" fill="{t['ink']}">从切片到三维表面</text>
  <text x="24" y="102" font-family="{SERIF_STACK}" font-size="16" font-weight="400" fill="{t['secondary']}">左图为公开 CT 92 个解剖结构与肝脏</text>
  <text x="24" y="126" font-family="{SERIF_STACK}" font-size="16" font-weight="400" fill="{t['secondary']}">Couinaud 八段 360° 电影级重建。</text>

  <line x1="24" y1="146" x2="396" y2="146" stroke="{t['hairline']}" stroke-width="1" />

  <text x="24" y="188" font-family="{LATIN_SERIF}" font-size="36" font-style="italic" fill="{t['ink']}">75</text>
  <text x="24" y="211" font-family="{SERIF_STACK}" font-size="14.5" fill="{t['secondary']}">项公开模型</text>

  <text x="150" y="188" font-family="{LATIN_SERIF}" font-size="36" font-style="italic" fill="{t['accent']}">3.9×</text>
  <text x="150" y="211" font-family="{SERIF_STACK}" font-size="14.5" fill="{t['secondary']}">三维冷建加速</text>

  <text x="286" y="188" font-family="{LATIN_SERIF}" font-size="36" font-style="italic" fill="{t['ink']}">27</text>
  <text x="286" y="211" font-family="{SERIF_STACK}" font-size="14.5" fill="{t['secondary']}">项镜像托管</text>

  <text x="24" y="246" font-family="{SERIF_STACK}" font-size="15.5" fill="{t['brass']}">点击左侧动图进入在线 WebGL2 交互剖切</text>
</svg>
"""


def render_section_header(mode: str, num: str, en_title: str, zh_title: str) -> str:
    """Crisp Times New Roman + 宋体 section divider SVG so editorial serif voice stays continuous."""
    t = THEMES[mode]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="960" height="44" viewBox="0 0 960 44" role="img" aria-label="{escape(en_title)} {escape(zh_title)}">
  <rect width="960" height="44" fill="{t['canvas']}" />
  <text x="0" y="29" font-family="{LATIN_SERIF}" font-style="italic"><tspan font-size="16" fill="{t['crimson']}">{escape(num)}</tspan><tspan dx="14" font-size="22" fill="{t['ink']}">{escape(en_title)}</tspan></text>
  <text x="958" y="28" text-anchor="end" font-family="{SERIF_STACK}" font-size="16.5" font-weight="400" letter-spacing="0.8" fill="{t['secondary']}">{escape(zh_title)}</text>
  <line x1="0" y1="42.5" x2="960" y2="42.5" stroke="{t['hairline']}" stroke-width="1" />
</svg>
"""


def _arrow_svg(kind: str, color: str) -> str:
    if kind == "down":
        return (
            f'<g stroke="{color}" stroke-width="1.5" stroke-linecap="square" stroke-linejoin="miter" fill="none">'
            f'<line x1="432" y1="34" x2="432" y2="62" />'
            f'<polyline points="424,54 432,62 440,54" />'
            f"</g>"
        )
    return (
        f'<g stroke="{color}" stroke-width="1.5" stroke-linecap="square" stroke-linejoin="miter" fill="none">'
        f'<line x1="423" y1="58" x2="441" y2="40" />'
        f'<polyline points="428,40 441,40 441,53" />'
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
    arr_col = t["primary_ink"] if is_primary else t["accent"]
    aria = escape(f"{title} — {meta}")
    total_h = 98 + bottom_gutter

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="468" height="{total_h}" viewBox="0 0 468 {total_h}" role="img" aria-label="{aria}">
  <rect x="0.5" y="0.5" width="467" height="97" fill="{bg}" stroke="{border}" stroke-width="1" />
  <text x="22" y="26" font-family="{LATIN_SERIF}" font-size="14" font-style="italic" fill="{num_col}">{escape(num)}</text>
  <text x="22" y="56" font-family="{SERIF_STACK}" font-size="22" font-weight="400" letter-spacing="0.6" fill="{title_col}">{escape(title)}</text>
  <text x="22" y="81" font-family="{LATIN_SERIF}" font-size="14" letter-spacing="0.5" fill="{meta_col}">{escape(meta)}</text>
  {_arrow_svg(arrow, arr_col)}
</svg>
"""


def _load_times_font(size: int, italic: bool = False):
    candidates = (
        ["C:/Windows/Fonts/timesi.ttf", "C:/Windows/Fonts/georgiai.ttf", "C:/Windows/Fonts/times.ttf"]
        if italic
        else ["C:/Windows/Fonts/timesbd.ttf", "C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/georgia.ttf"]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def generate_fig2_panels() -> None:
    specs = [
        ("fig2_a_ct.png",  "a", "CT · KiTS23",  ROOT / "assets" / "public_samples" / "public_ct_kits23_3d.png", 1.05, 1.04),
        ("fig2_b_mri.png", "b", "MRI · BraTS",  ROOT / "assets" / "public_samples" / "public_mri_brats_3d.png", 1.48, 1.15),
        ("fig2_c_us.png",  "c", "US · CAMUS",   ROOT / "assets" / "public_samples" / "public_us_camus_cardiac_fusion.png", 1.04, 1.02),
    ]
    W, H = 520, 420
    PAD = 18
    font_letter = _load_times_font(30, italic=False)
    font_tag = _load_times_font(19, italic=True)

    for out_name, letter, tag, src_p, bright, contr in specs:
        im = Image.open(src_p).convert("RGB")
        if abs(bright - 1.0) > 0.01:
            im = ImageEnhance.Brightness(im).enhance(bright)
        if abs(contr - 1.0) > 0.01:
            im = ImageEnhance.Contrast(im).enhance(contr)

        avail_w = W - PAD * 2
        avail_h = H - PAD * 2 - 18
        scale = min(avail_w / im.width, avail_h / im.height)
        nw = max(1, int(round(im.width * scale)))
        nh = max(1, int(round(im.height * scale)))
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (W, H), (11, 27, 26))
        ox = (W - nw) // 2
        oy = (H - nh) // 2 + 8
        canvas.paste(resized, (ox, oy))

        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, W - 1, H - 1], outline=(52, 74, 70), width=1)
        draw.text((16, 8), letter, fill=(248, 247, 243), font=font_letter)
        bbox = draw.textbbox((0, 0), tag, font=font_tag)
        tw = bbox[2] - bbox[0]
        draw.text((W - tw - 16, 13), tag, fill=(214, 189, 138), font=font_tag)
        canvas.save(OUT_DIR / out_name, optimize=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cards = [
        ("install", "I.",   "下载 Windows 安装包", "One-Click Installer · v3.0.0 · 469.7 MB", "down", True,  8),
        ("atlas",   "II.",  "在线三维交互图谱",     "Living WebGL2 Atlas · 5 Modes & XYZ Slice", "ne", False, 8),
        ("weights", "III.", "核心适配权重",         "Adapted nnU-Net v2 · 5 Models",           "down", False, 0),
        ("mirror",  "IV.",  "公开权重备份镜像",     "Public Backup Mirror · 22 Models",        "ne",   False, 0),
    ]
    sections = [
        ("sec-multimodal", "Fig. 2", "Multimodal imaging",  "多模态公开数据实测"),
        ("sec-summary",    "§ 1",    "Technical summary",   "核心技术规格"),
        ("sec-quickstart", "§ 2",    "Quick start",         "三步快速部署"),
        ("sec-license",    "§ 3",    "Research use & license", "科研声明与开源协议"),
    ]

    written = 0
    for mode in ("light", "dark"):
        (OUT_DIR / f"masthead-{mode}.svg").write_text(render_masthead(mode), encoding="utf-8")
        (OUT_DIR / f"cover-note-{mode}.svg").write_text(render_cover_note(mode), encoding="utf-8")
        written += 2
        for slug, num, title, meta, arrow, is_primary, gutter in cards:
            svg = render_card(mode, num, title, meta, arrow, is_primary=is_primary, bottom_gutter=gutter)
            (OUT_DIR / f"{slug}-{mode}.svg").write_text(svg, encoding="utf-8")
            written += 1
        for slug, num, en_t, zh_t in sections:
            (OUT_DIR / f"{slug}-{mode}.svg").write_text(render_section_header(mode, num, en_t, zh_t), encoding="utf-8")
            written += 1

    generate_fig2_panels()
    print(f"GENERATED_EDITORIAL_SVGS={written} + 3 luminance-balanced Fig.2 panels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
