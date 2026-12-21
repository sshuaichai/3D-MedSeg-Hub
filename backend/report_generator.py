"""
Self-contained Clinical HTML Report Generator (with headless MPR + 3D PNG snapshots).

Uses pure NumPy + Matplotlib (Agg backend) so it works reliably in GUI, CLI,
and unattended batch queues without any OpenGL/GPU dependency.
"""

from __future__ import annotations

import base64
import html
import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np


def build_label_lut() -> np.ndarray:
    """256-color palette where indices 1..255 are non-zero distinct colors."""
    rng = np.random.default_rng(42)
    lut = np.zeros((256, 3), dtype=np.uint8)
    palette = [
        (255, 107, 107), (78, 205, 196), (255, 209, 102), (116, 185, 255),
        (162, 155, 254), (85, 239, 196), (253, 121, 168), (250, 177, 160),
        (129, 236, 236), (244, 162, 97), (46, 204, 113), (52, 152, 219),
        (231, 76, 60), (241, 196, 15), (155, 89, 182), (26, 188, 156),
    ]
    for i in range(1, 256):
        if i <= len(palette):
            lut[i] = palette[i - 1]
        else:
            lut[i] = rng.integers(75, 242, size=3, dtype=np.uint8)
    return lut


LABEL_LUT = build_label_lut()


def label_ids_to_lut_indices(mask_arr: np.ndarray) -> np.ndarray:
    """Safe uint16 -> LUT index mapping that never wraps label 255 to 0."""
    out = np.zeros_like(mask_arr, dtype=np.uint8)
    fg = mask_arr > 0
    if np.any(fg):
        out[fg] = (((mask_arr[fg].astype(np.int64) - 1) % 255) + 1).astype(np.uint8)
    return out


def render_3d_shaded_projection(
    mask_data: np.ndarray,
    azimuth_deg: float = 25.0,
    elevation_deg: float = 15.0,
    max_dim: int = 160,
    visible_labels: Optional[set] = None,
) -> np.ndarray:
    """Fast pure-NumPy 3D depth-shaded multi-organ projection (returns RGB uint8 image)."""
    arr = mask_data
    if visible_labels is not None:
        arr = np.where(np.isin(arr, list(visible_labels)), arr, 0)

    # Downsample aggressively for real-time responsiveness
    factor = max(1, int(math_ceil_div(max(arr.shape), max_dim)))
    if factor > 1:
        arr = arr[::factor, ::factor, ::factor]

    out_size = 240
    canvas = np.full((out_size, out_size, 3), 10, dtype=np.uint8)
    canvas[..., 1] = 14
    canvas[..., 2] = 22

    coords = np.argwhere(arr > 0)
    if len(coords) == 0:
        return canvas

    # Extract surface voxels only (fast 6-neighbor check)
    fg = arr > 0
    padded = np.pad(fg, 1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1, 1:-1]
        & padded[:-2, 1:-1, 1:-1]
        & padded[2:, 1:-1, 1:-1]
        & padded[1:-1, :-2, 1:-1]
        & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, 1:-1, :-2]
        & padded[1:-1, 1:-1, 2:]
    )
    surface = fg & (~interior)
    sc = np.argwhere(surface)
    if len(sc) == 0:
        sc = coords
    labels = arr[sc[:, 0], sc[:, 1], sc[:, 2]]

    # Cap point count for snappy interactivity
    if len(sc) > 35000:
        step = max(1, len(sc) // 35000)
        sc = sc[::step]
        labels = labels[::step]

    center = np.array(arr.shape, dtype=np.float32) / 2.0
    pts = sc.astype(np.float32) - center[None, :]
    scale = float(max(arr.shape))
    pts /= max(scale, 1.0)

    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    cz, sz = np.cos(az), np.sin(az)
    cx, sx = np.cos(el), np.sin(el)

    # Rotate around Z (superior-inferior), then tilt around X
    x1 = pts[:, 0] * cz - pts[:, 1] * sz
    y1 = pts[:, 0] * sz + pts[:, 1] * cz
    z1 = pts[:, 2]

    y2 = y1 * cx - z1 * sx
    z2 = y1 * sx + z1 * cx

    px = np.clip(((x1 * 1.25 + 0.5) * (out_size - 1)).astype(np.int32), 0, out_size - 1)
    py = np.clip(((-z2 * 1.25 + 0.5) * (out_size - 1)).astype(np.int32), 0, out_size - 1)
    depth = y2  # larger = further away (back-to-front painter's sort)

    order = np.argsort(depth)[::-1]
    px, py, labels, depth = px[order], py[order], labels[order], depth[order]

    dmin, dmax = float(depth.min()), float(depth.max())
    dnorm = 1.0 - np.clip((depth - dmin) / max(dmax - dmin, 1e-4), 0.0, 1.0)
    shade = 0.38 + 0.62 * dnorm

    lut_idx = label_ids_to_lut_indices(labels)
    colors = LABEL_LUT[lut_idx].astype(np.float32) * shade[:, None]
    canvas[py, px] = np.clip(colors, 0, 255).astype(np.uint8)
    return canvas


def math_ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _compose_overlay(img_2d: np.ndarray, mask_2d: np.ndarray, center: float, width: float, alpha: float = 0.45) -> np.ndarray:
    low, high = center - width / 2.0, center + width / 2.0
    gray = (np.clip((img_2d - low) / max(high - low, 1e-3), 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    fg = mask_2d > 0
    if np.any(fg):
        c = LABEL_LUT[label_ids_to_lut_indices(mask_2d[fg])]
        rgb[fg] = np.clip((1.0 - alpha) * rgb[fg].astype(np.float32) + alpha * c.astype(np.float32), 0, 255).astype(np.uint8)
    return rgb


def _png_bytes_to_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def render_report_snapshot(
    image_path: Path,
    mask_path: Path,
    out_png: Optional[Path] = None,
    wl_center: Optional[float] = None,
    wl_width: Optional[float] = None,
) -> Tuple[bytes, bytes]:
    """Return (triplanar_png_bytes, view3d_png_bytes) and optionally save triplanar_png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_nii = nib.as_closest_canonical(nib.load(str(image_path)))
    msk_nii = nib.as_closest_canonical(nib.load(str(mask_path)))
    vol = img_nii.get_fdata(dtype=np.float32)
    msk = np.rint(msk_nii.get_fdata()).astype(np.int32)
    if vol.ndim == 4:
        vol = vol[..., 0]
    if msk.ndim == 4:
        msk = msk[..., 0]

    if wl_center is None or wl_width is None:
        from windowing import compute_modality_windowing
        mn, mx = float(np.nanmin(vol)), float(np.nanmax(vol))
        mod_guess = "CT" if mn < -200 else ("US" if (mn >= 0 and mx <= 255.5) else "MR")
        w_auto = compute_modality_windowing(vol, mod_guess)
        wl_center = float(w_auto["wl_center"])
        wl_width = float(w_auto["wl_width"])

    zooms = tuple(float(z) for z in img_nii.header.get_zooms()[:3])
    nx, ny, nz = vol.shape[:3]
    cx, cy, cz = nx // 2, ny // 2, nz // 2
    if np.any(msk > 0):
        coords = np.argwhere(msk > 0)
        med = np.median(coords, axis=0).astype(int)
        cx, cy, cz = int(med[0]), int(med[1]), int(med[2])

    same_shape = vol.shape[:3] == msk.shape[:3]
    m_ax = np.rot90(msk[:, :, cz]) if same_shape else np.zeros((ny, nx), dtype=np.int32)
    m_co = np.rot90(msk[:, cy, :]) if same_shape else np.zeros((nz, nx), dtype=np.int32)
    m_sa = np.rot90(msk[cx, :, :]) if same_shape else np.zeros((nz, ny), dtype=np.int32)

    ax = _compose_overlay(np.rot90(vol[:, :, cz]), m_ax, wl_center, wl_width)
    co = _compose_overlay(np.rot90(vol[:, cy, :]), m_co, wl_center, wl_width)
    sa = _compose_overlay(np.rot90(vol[cx, :, :]), m_sa, wl_center, wl_width)
    v3d = render_3d_shaded_projection(msk, azimuth_deg=30.0, elevation_deg=15.0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), facecolor="#0b0f17")
    for a, img, title, asp in [
        (axes[0], ax, f"Axial (z={cz})", zooms[1] / max(zooms[0], 1e-3)),
        (axes[1], co, f"Coronal (y={cy})", zooms[2] / max(zooms[0], 1e-3)),
        (axes[2], sa, f"Sagittal (x={cx})", zooms[2] / max(zooms[1], 1e-3)),
    ]:
        a.imshow(img, aspect=asp)
        a.set_title(title, color="#e6edf7", fontsize=11)
        a.axis("off")
    plt.tight_layout(pad=0.6)
    buf_mpr = io.BytesIO()
    fig.savefig(buf_mpr, format="png", dpi=110, facecolor="#0b0f17")
    plt.close(fig)
    triplanar_bytes = buf_mpr.getvalue()

    fig2, ax2 = plt.subplots(1, 1, figsize=(4.2, 4.2), facecolor="#0b0f17")
    ax2.imshow(v3d)
    ax2.set_title("3D Segmented Preview", color="#e6edf7", fontsize=11)
    ax2.axis("off")
    plt.tight_layout(pad=0.3)
    buf_3d = io.BytesIO()
    fig2.savefig(buf_3d, format="png", dpi=110, facecolor="#0b0f17")
    plt.close(fig2)
    v3d_bytes = buf_3d.getvalue()

    if out_png:
        out_png = Path(out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(triplanar_bytes)

    return triplanar_bytes, v3d_bytes


def generate_html_report(
    output_html: Path,
    image_path: Path,
    mask_path: Path,
    stats_rows: List[Dict[str, Any]],
    biomarkers: Dict[str, Any],
    meta: Dict[str, Any],
    wl_center: Optional[float] = None,
    wl_width: Optional[float] = None,
) -> Path:
    """Generate a self-contained bilingual HTML clinical report (printable to PDF)."""
    output_html = Path(output_html).resolve()
    output_html.parent.mkdir(parents=True, exist_ok=True)

    mpr_png, v3d_png = render_report_snapshot(
        image_path=image_path,
        mask_path=mask_path,
        out_png=output_html.parent / "report_triplanar.png",
        wl_center=wl_center,
        wl_width=wl_width,
    )
    mpr_b64 = _png_bytes_to_b64(mpr_png)
    v3d_b64 = _png_bytes_to_b64(v3d_png)

    # Cards
    cards_html = [
        f'<div class="card"><div class="label">检出解剖结构 / Structures</div><div class="val">{biomarkers.get("total_structures", len(stats_rows))}</div></div>',
        f'<div class="card"><div class="label">分割总体积 / Total Volume</div><div class="val">{biomarkers.get("total_segmented_volume_ml", 0)} mL</div></div>',
        f'<div class="card"><div class="label">模态 / Modality</div><div class="val">{html.escape(str(biomarkers.get("modality", meta.get("modality", "CT"))))}</div></div>',
    ]
    pul = biomarkers.get("pulmonary") or {}
    if "laa_950_pct" in pul:
        cards_html.append(
            f'<div class="card"><div class="label">肺气肿指数 LAA-950%</div><div class="val">{pul["laa_950_pct"]}%</div></div>'
        )
    hep = biomarkers.get("hepatic") or {}
    if "liver_volume_ml" in hep:
        cards_html.append(
            f'<div class="card"><div class="label">肝脏体积 / 均值 HU</div><div class="val">{hep["liver_volume_ml"]} mL / {hep.get("liver_mean_hu", "-")}</div></div>'
        )

    # Table rows
    table_trs: List[str] = []
    for r in stats_rows:
        table_trs.append(
            "<tr>"
            f"<td>{r.get('label_id')}</td>"
            f"<td>{html.escape(str(r.get('structure_name_zh', '')))}</td>"
            f"<td><code>{html.escape(str(r.get('structure_name_en', '')))}</code></td>"
            f"<td>{r.get('volume_ml', '-')}</td>"
            f"<td>{r.get('surface_area_cm2', '-')}</td>"
            f"<td>{r.get('max_diameter_mm', '-')}</td>"
            f"<td>{r.get('sphericity', '-')}</td>"
            f"<td>{r.get('components_count', '-')}</td>"
            f"<td>{r.get('mean_intensity', '-')} ± {r.get('std_intensity', '-')}</td>"
            f"<td>{r.get('median_intensity', '-')} ({r.get('p05_intensity', '-')}, {r.get('p95_intensity', '-')})</td>"
            "</tr>"
        )

    sym_trs: List[str] = []
    for s in (biomarkers.get("symmetry") or []):
        sym_trs.append(
            "<tr>"
            f"<td>{html.escape(str(s.get('organ_zh', '')))}</td>"
            f"<td>{s.get('left_volume_ml')}</td>"
            f"<td>{s.get('right_volume_ml')}</td>"
            f"<td>{s.get('diff_ml')}</td>"
            f"<td>{s.get('asymmetry_pct')}%</td>"
            "</tr>"
        )
    sym_section = ""
    if sym_trs:
        sym_section = (
            "<h2>双侧脏器对称性分析 (Bilateral Symmetry)</h2>"
            "<table><thead><tr><th>器官</th><th>左侧 (mL)</th><th>右侧 (mL)</th><th>左-右差值 (mL)</th><th>不对称率 (%)</th></tr></thead>"
            f"<tbody>{''.join(sym_trs)}</tbody></table>"
        )

    meta_items = "".join(
        f"<div><strong>{html.escape(str(k))}：</strong>{html.escape(str(v))}</div>"
        for k, v in meta.items()
        if k != "clinical_disclaimer"
    )
    disclaimer = html.escape(str(meta.get("clinical_disclaimer", "仅供科研、教学与临床辅助参考，不作为独立临床诊断依据。")))
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>3D MedSeg Hub 临床定量分析报告</title>
<style>
  body {{ font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif; background: #f4f6fa; color: #1a2433; margin: 0; padding: 24px; }}
  .page {{ max-width: 1120px; margin: auto; background: #ffffff; border-radius: 10px; padding: 28px 34px; box-shadow: 0 6px 24px rgba(15,23,42,.08); }}
  h1 {{ margin: 0 0 6px 0; font-size: 22px; color: #0f2942; }}
  .sub {{ color: #5b6d87; font-size: 13px; margin-bottom: 18px; }}
  h2 {{ font-size: 16px; color: #0f2942; border-left: 4px solid #2ea89f; padding-left: 10px; margin-top: 24px; }}
  .meta {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px 18px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 16px; font-size: 12.5px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-top: 14px; }}
  .card {{ background: #f0f9f8; border: 1px solid #c5ece8; border-radius: 8px; padding: 12px 14px; }}
  .card .label {{ font-size: 11.5px; color: #476468; }}
  .card .val {{ font-size: 20px; font-weight: 700; color: #0f4c52; margin-top: 4px; }}
  .imgs {{ display: grid; grid-template-columns: 2.8fr 1fr; gap: 12px; margin-top: 12px; align-items: stretch; }}
  .imgs img {{ width: 100%; border-radius: 8px; background: #0b0f17; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 12px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }}
  th {{ background: #172536; color: #ffffff; font-weight: 600; }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  code {{ font-size: 11px; color: #334155; }}
  .disc {{ margin-top: 22px; padding: 10px 14px; background: #fff7ed; border: 1px solid #fed7aa; border-radius: 6px; font-size: 12px; color: #9a3412; }}
  @media print {{ body {{ background: #fff; padding: 0; }} .page {{ box-shadow: none; padding: 12px; }} }}
</style>
</head>
<body>
<div class="page">
  <h1>3D MedSeg Hub — 临床 3D 智能分割定量分析报告</h1>
  <div class="sub">生成时间：{generated_at} · Quantitative 3D Segmentation Report (Printable to PDF via Ctrl+P)</div>
  <div class="meta">{meta_items}</div>
  <div class="cards">{''.join(cards_html)}</div>
  <h2>三平面 MPR 与 3D 表面可视化 (Tri-Planar & 3D Preview)</h2>
  <div class="imgs">
    <img src="data:image/png;base64,{mpr_b64}" alt="Tri-Planar MPR" />
    <img src="data:image/png;base64,{v3d_b64}" alt="3D Surface Preview" />
  </div>
  {sym_section}
  <h2>3D 解剖结构定量明细 (3D Morphometry & Intensity Table)</h2>
  <table>
    <thead>
      <tr>
        <th>ID</th><th>中文名称</th><th>英文名称</th><th>体积 (mL)</th><th>表面积 (cm²)</th>
        <th>最大径 (mm)</th><th>球形度</th><th>连通域</th><th>均值 ± SD</th><th>中位 (P5, P95)</th>
      </tr>
    </thead>
    <tbody>{''.join(table_trs)}</tbody>
  </table>
  <div class="disc"><strong>临床声明 / Disclaimer：</strong>{disclaimer}</div>
</div>
</body>
</html>"""
    output_html.write_text(doc, encoding="utf-8")
    return output_html
