// Publication-Grade Colorblind-Safe Palettes (Nature / Radiology / Okabe-Ito / Paul Tol)
// Mirrors backend/palettes.py for 0ms live 3D PBR + 2D MPR synchronization.

export const PUBLICATION_PALETTES = {
  radiology: {
    id: "radiology",
    name: "Radiology 期刊配色 (RSNA · 按类别)",
    journal: "RSNA Radiology / RadioGraphics · 医学印刷矿物色",
    colors: [
      "#B34636", "#21567E", "#D89E3C", "#2B8778",
      "#A87CA8", "#78B4DF", "#DFB694", "#708C4F",
      "#E2D7C1", "#467387", "#B66D45", "#6FA89E",
      "#9C5C74", "#C9A96E", "#647AA3", "#A68B78",
    ],
  },
  nature_npg: {
    id: "nature_npg",
    name: "Nature 期刊 (NPG · 色盲优化)",
    journal: "Nature / Nature Medicine",
    colors: [
      "#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4",
      "#91D1C2", "#B09C85", "#D9A05B", "#7E6148", "#A8B6CC", "#C97A9D",
    ],
  },
  okabe_ito: {
    id: "okabe_ito",
    name: "Okabe-Ito 权威色盲友好",
    journal: "Nature Methods (Wong 2011)",
    colors: [
      "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00",
      "#CC79A7", "#C8C8C8", "#88CCEE", "#DDAA33", "#44AA99", "#AA4499",
    ],
  },
  tol_muted: {
    id: "tol_muted",
    name: "Paul Tol 莫兰迪学术 (Lancet/Cell)",
    journal: "Paul Tol Muted · 色盲安全",
    colors: [
      "#CC6677", "#88CCEE", "#44AA99", "#DDCC77", "#332288", "#AA4499",
      "#999933", "#882255", "#6699CC", "#117733", "#DDDDDD", "#EE99AA",
    ],
  },
  high_contrast: {
    id: "high_contrast",
    name: "高对比色盲零混淆 (Vibrant)",
    journal: "Paul Tol Vibrant · 全色盲安全",
    colors: [
      "#EE7733", "#0077BB", "#33BBEE", "#EE3377", "#009988", "#CC3311",
      "#FFCC66", "#BBBBBB", "#4477AA", "#66CCEE", "#AA3377", "#DDAA33",
    ],
  },
};

export const DEFAULT_PALETTE_ID = "radiology";

export function getPaletteColors(paletteId) {
  const entry = PUBLICATION_PALETTES[paletteId] || PUBLICATION_PALETTES[DEFAULT_PALETTE_ID];
  return entry.colors;
}

export function colorForLabelId(labelId, paletteId = DEFAULT_PALETTE_ID, customColors = null) {
  const lid = Number(labelId);
  if (!Number.isFinite(lid) || lid <= 0) return "#B34636";
  if (customColors) {
    const ov = customColors[String(lid)] || customColors[lid];
    if (typeof ov === "string" && /^#[0-9a-fA-F]{6}$/.test(ov)) return ov.toUpperCase();
  }
  const cols = getPaletteColors(paletteId);
  return cols[(lid - 1) % cols.length];
}
