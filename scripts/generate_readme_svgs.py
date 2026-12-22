"""Generate Nature / RSNA Radiology editorial SVGs (light + dark adaptive pairs)
strictly using Times New Roman (English/Latin/Numerals) + 宋体 (Chinese) without faux-bold,
compact small-icon action pills with subtle SVG pulse micro-animation, serif section headers,
and pixel-identical Fig. 2 & Extended Data Fig. 1 panels.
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
        "icon_bg": "#E9F2F0",
        "primary_bg": "#00665E",
        "primary_ink": "#FFFEFB",
        "primary_sub": "#D5EEE8",
        "primary_icon_bg": "#0F7A71",
        "pulse": "#25BFA3",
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
        "icon_bg": "#1A2E2C",
        "primary_bg": "#57BCAE",
        "primary_ink": "#081716",
        "primary_sub": "#12342F",
        "primary_icon_bg": "#45A99B",
        "pulse": "#7FF0DC",
    },
}

SERIF_STACK = "'Times New Roman', 'Songti SC', 'STSong', 'SimSun', '宋体', serif"
LATIN_SERIF = "'Times New Roman', Times, serif"


def render_masthead(mode: str) -> str:
    t = THEMES[mode]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="960" height="128" viewBox="0 0 960 128" role="img" aria-label="3D MedSeg Hub — 三维医学影像分割与电影级重建工作站">
  <rect width="960" height="128" fill="{t['canvas']}" />
  <rect x="0" y="0" width="960" height="2.5" fill="{t['accent']}" />
  <line x1="0" y1="127.5" x2="960" y2="127.5" stroke="{t['hairline']}" stroke-width="1" />
  <g transform="translate(722, 22)">
    <circle cx="0" cy="0" r="3.5" fill="{t['pulse']}">
      <animate attributeName="opacity" values="1;0.35;1" dur="2.4s" repeatCount="indefinite" />
    </circle>
    <circle cx="0" cy="0" r="3.5" fill="none" stroke="{t['pulse']}" stroke-width="1.2">
      <animate attributeName="r" values="3.5;9.5" dur="2.4s" repeatCount="indefinite" />
      <animate attributeName="opacity" values="0.75;0" dur="2.4s" repeatCount="indefinite" />
    </circle>
  </g>
  <text x="958" y="26" text-anchor="end" font-family="{LATIN_SERIF}" font-size="14" font-style="italic" letter-spacing="0.9" fill="{t['crimson']}">Medical Imaging Atlas · Vol. 3.1</text>
  <text x="958" y="46" text-anchor="end" font-family="{LATIN_SERIF}" font-size="13" letter-spacing="0.7" fill="{t['secondary']}">Windows x64 · 75 Public Models · ≤8 GB VRAM</text>
  <text x="0" y="73" font-family="{LATIN_SERIF}" font-size="54" font-weight="400" font-style="italic" letter-spacing="-1.1" fill="{t['ink']}">3D MedSeg Hub</text>
  <text x="2" y="106" font-family="{SERIF_STACK}" font-size="19.5" font-weight="400" letter-spacing="1.0" fill="{t['secondary']}">三维医学影像分割与电影级重建工作站</text>
  <text x="958" y="106" text-anchor="end" font-family="{LATIN_SERIF}" font-size="15" font-style="italic" fill="{t['brass']}">CT · MRI · Ultrasound</text>
</svg>
"""


def render_cover_note(mode: str) -> str:
    """Compact right-hand 42% editorial monograph card paired beside demo_3d_turntable.gif."""
    t = THEMES[mode]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="420" height="266" viewBox="0 0 420 266" role="img" aria-label="Fig. 1 立体解剖重建摘要">
  <rect x="0.5" y="0.5" width="419" height="265" rx="6" fill="{t['card_bg']}" stroke="{t['hairline']}" stroke-width="1" />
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


def _pill_icon_svg(kind: str, stroke: str) -> str:
    if kind == "download":
        return (
            f'<g transform="translate(15, 13)" stroke="{stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none">'
            f'<path d="M9 2v10"/><path d="M5.5 8.5L9 12l3.5-3.5"/><path d="M3 15.5h12"/>'
            f"</g>"
        )
    if kind == "cube":
        return (
            f'<g transform="translate(15, 13)" stroke="{stroke}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none">'
            f'<polygon points="9,1.8 15.8,5.6 15.8,13.2 9,17 2.2,13.2 2.2,5.6"/>'
            f'<polyline points="2.2,5.6 9,9.4 15.8,5.6"/><line x1="9" y1="9.4" x2="9" y2="17"/>'
            f"</g>"
        )
    if kind == "layers":
        return (
            f'<g transform="translate(15, 13)" stroke="{stroke}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none">'
            f'<polygon points="9,2.2 16,6 9,9.8 2,6"/>'
            f'<polyline points="2,10 9,13.8 16,10"/><polyline points="2,13.6 9,17.2 16,13.6"/>'
            f"</g>"
        )
    return (
        f'<g transform="translate(15, 13)" stroke="{stroke}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none">'
        f'<path d="M5.5 14.5h8.2a3.3 3.3 0 0 0 .4-6.56A4.8 4.8 0 0 0 4.8 6.9a3.4 3.4 0 0 0 .7 7.6z"/>'
        f'<path d="M9 9.5v4.5"/><path d="M7.2 12.2L9 14l1.8-1.8"/>'
        f"</g>"
    )


def render_icon_pill(
    mode: str,
    title: str,
    meta: str,
    icon_kind: str,
    is_primary: bool = False,
) -> str:
    """Sleek compact small-icon action pill (all 4 sit cleanly in ONE horizontal row!)."""
    t = THEMES[mode]
    bg = t["primary_bg"] if is_primary else t["card_bg"]
    border = t["primary_bg"] if is_primary else t["hairline"]
    icon_box = t["primary_icon_bg"] if is_primary else t["icon_bg"]
    icon_col = t["primary_ink"] if is_primary else t["accent"]
    title_col = t["primary_ink"] if is_primary else t["ink"]
    meta_col = t["primary_sub"] if is_primary else t["secondary"]
    aria = escape(f"{title} — {meta}")

    pulse_dot = (
        f'<circle cx="216" cy="14" r="3" fill="{t["pulse"]}">'
        f'<animate attributeName="opacity" values="1;0.3;1" dur="2s" repeatCount="indefinite" />'
        f"</circle>"
        if is_primary
        else ""
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="232" height="46" viewBox="0 0 232 46" role="img" aria-label="{aria}">
  <rect x="0.5" y="0.5" width="231" height="45" rx="8" fill="{bg}" stroke="{border}" stroke-width="1" />
  <rect x="8" y="7" width="32" height="32" rx="6" fill="{icon_box}" />
  {_pill_icon_svg(icon_kind, icon_col)}
  <text x="48" y="21.5" font-family="{SERIF_STACK}" font-size="14.5" font-weight="400" letter-spacing="0.4" fill="{title_col}">{escape(title)}</text>
  <text x="48" y="37" font-family="{LATIN_SERIF}" font-size="11.5" letter-spacing="0.3" fill="{meta_col}">{escape(meta)}</text>
  {pulse_dot}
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


def _render_uniform_panels(specs: list[tuple[str, str, str, Path, float, float]]) -> None:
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


def generate_fig2_panels() -> None:
    _render_uniform_panels([
        ("fig2_a_ct.png",  "a", "CT · KiTS23",  ROOT / "assets" / "public_samples" / "public_ct_kits23_3d.png", 1.05, 1.04),
        ("fig2_b_mri.png", "b", "MRI · BraTS",  ROOT / "assets" / "public_samples" / "public_mri_brats_3d.png", 1.48, 1.15),
        ("fig2_c_us.png",  "c", "US · CAMUS",   ROOT / "assets" / "public_samples" / "public_us_camus_cardiac_fusion.png", 1.04, 1.02),
    ])


def generate_ext_fig1_panels() -> None:
    """Generate 3 strictly identical 520x420 Extended Data Fig. 1 material preset panels."""
    _render_uniform_panels([
        ("ext_fig1_a_solid.png",    "a", "Cinematic Solid",   ROOT / "assets" / "renders" / "surgical_solid.png",    1.04, 1.03),
        ("ext_fig1_b_shell.png",    "b", "Translucent Shell", ROOT / "assets" / "renders" / "surgical_shell.png",    1.08, 1.04),
        ("ext_fig1_c_vascular.png", "c", "Vascular & Bone",   ROOT / "assets" / "renders" / "surgical_vascular.png", 1.05, 1.03),
    ])


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pills = [
        ("install", "Windows 安装包", "v3.1.0 · 472.0 MB", "download", True),
        ("atlas",   "在线三维图谱",   "WebGL2 交互剖切",    "cube",     False),
        ("weights", "核心适配权重",   "5 nnU-Net v2",      "layers",   False),
        ("mirror",  "公开备份镜像",   "22 Public Weights", "cloud",    False),
    ]
    sections = [
        ("sec-interface",  "Fig. 2", "Workstation interface",  "桌面工作台实景界面"),
        ("sec-multimodal", "Fig. 3", "Multimodal imaging",     "多模态公开数据实测"),
        ("sec-summary",    "§ 1",    "Technical summary",      "核心技术规格"),
        ("sec-quickstart", "§ 2",    "Quick start",            "三步快速部署"),
        ("sec-license",    "§ 3",    "Research use & license", "科研声明与开源协议"),
    ]

    written = 0
    for mode in ("light", "dark"):
        (OUT_DIR / f"masthead-{mode}.svg").write_text(render_masthead(mode), encoding="utf-8")
        (OUT_DIR / f"cover-note-{mode}.svg").write_text(render_cover_note(mode), encoding="utf-8")
        written += 2
        for slug, title, meta, icon_kind, is_primary in pills:
            svg = render_icon_pill(mode, title, meta, icon_kind, is_primary=is_primary)
            (OUT_DIR / f"{slug}-{mode}.svg").write_text(svg, encoding="utf-8")
            written += 1
        for slug, num, en_t, zh_t in sections:
            (OUT_DIR / f"{slug}-{mode}.svg").write_text(render_section_header(mode, num, en_t, zh_t), encoding="utf-8")
            written += 1

    generate_fig2_panels()
    generate_ext_fig1_panels()
    print(f"GENERATED_EDITORIAL_SVGS={written} + 3 Fig.2 panels + 3 equal Extended Data Fig.1 panels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
