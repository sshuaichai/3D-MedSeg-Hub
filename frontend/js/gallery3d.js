// 3D Rendering Gallery (3D 渲染长廊)
// Architecture:
// - Single shared THREE.WebGLRenderer (1 WebGL2 context for ALL 4/6/8 cells -> 0 context-loss crashes!)
// - Real clinical GLB meshes + Radiology PBR studio environment + hardware WebGL2 clipping planes
// - 4-up (2x2), 6-up (3x2), 8-up (4x2) comparative grid
// - Toggleable "仅 3D 标签" vs "显示图像 (每格 2x2 四分屏: 轴/冠/矢 + 3D)"
// - Synchronized drag orbit + 1-click Auto-Spin + 1-click Anatomical Plane Cine-Sweep (1x/1.5x/2x)
// - Cross-plane click-to-locate (Axial/Coronal/Sagittal <-> 3D glowing slice indicator & optional live cut)
// - Local zoom & pan per cell + double-click full-screen cell magnification

import { apiGet, apiPost, pickBatchFolder, pickMultiFiles, toast } from "./api.js";
import { colorForLabelId, DEFAULT_PALETTE_ID, getPaletteColors } from "./palettes.js";
import { ROIMagnifierOverlay } from "./magnifier.js";
import {
  RENDER_MODE_MAP,
  attachUnified3DShader,
  applyUnifiedPresetToMesh,
  computeTightDepthRange,
  cycleRenderModeId,
  isLightHexColor,
} from "./render_modes_3d.js";

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const CINE_CFG = {
  axial:    { start: 1.0, end: 0.0, dir: -1, flip: false, color: 0x38bdf8, label: "横断面(上→下)" },
  coronal:  { start: 1.0, end: 0.0, dir: -1, flip: false, color: 0xa78bfa, label: "冠状面(前→后)" },
  sagittal: { start: 0.0, end: 1.0, dir:  1, flip: true,  color: 0xf59e0b, label: "矢状面(左→右)" },
};

function buildGalleryStudioEnv(THREE, renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x0b1220);
  const panels = [
    { pos: [-6,  7,  7], rot: [0.55, -0.60, 0], size: [6, 5], color: 0xfff1db, power: 2.3 },
    { pos: [ 7,  3,  6], rot: [0.25,  0.75, 0], size: [6, 5], color: 0xdceaff, power: 0.9 },
    { pos: [ 4,  5, -8], rot: [-0.4,  2.65, 0], size: [5, 4], color: 0xbbd9ff, power: 1.7 },
    { pos: [ 0,  9,  0], rot: [Math.PI / 2, 0, 0], size: [7, 7], color: 0xffffff, power: 0.65 },
  ];
  for (const p of panels) {
    const m = new THREE.Mesh(
      new THREE.PlaneGeometry(p.size[0], p.size[1]),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(p.color).multiplyScalar(p.power), side: THREE.DoubleSide }),
    );
    m.position.set(...p.pos);
    m.rotation.set(...p.rot);
    envScene.add(m);
  }
  const rt = pmrem.fromScene(envScene, 0.04);
  envScene.traverse((o) => { o.geometry?.dispose?.(); o.material?.dispose?.(); });
  pmrem.dispose();
  return rt.texture;
}

export class Gallery3DController {
  constructor() {
    this.slots = []; // server slot meta list
    this.cellStates = new Map(); // slot_id -> per-cell 3D + MPR runtime state
    this.layoutCount = 8; // 4 | 6 | 8
    this.viewMode = "3d_only"; // "3d_only" | "dual_axial" | "dual_coronal" | "dual_sagittal" | "quad"
    this.showImages = false; // kept in sync with this.viewMode !== "3d_only"
    this.preset = "cinematic"; // "cinematic" | "solid" | "shell"
    this.paletteId = DEFAULT_PALETTE_ID;
    this.colorMode = "by_class"; // "by_class" (auto per-class Radiology colors for multi-label volumes!) | "per_slot" | "uniform"
    this.uniformColor = getPaletteColors(DEFAULT_PALETTE_ID)[0];
    this.bgColor = "#000000";
    this.toolMode = "orbit"; // "orbit" | "pan" | "magnifier"
    this.syncOrbit = true;
    this.autoSpin = false;
    this.globalWl = -600;
    this.globalWw = 1500;
    this.globalAlpha = 0.55;
    this.globalMprZoom = 1.0;
    this.maximizedSlotId = null;
    this.hasInitializedShowcase = false;

    // Shared camera angles & screen-space pan (radians / normalized radius units)
    this.sharedAz = 0.42;
    this.sharedEl = 0.24;
    this.sharedDistScale = 1.0;
    this.sharedPanX = 0.0;
    this.sharedPanY = 0.0;

    // Shared anatomical slice cine-sweep state
    this.clipActive = false;
    this.clipAxis = "axial"; // "axial" | "coronal" | "sagittal"
    this.clipFrac = 0.5;
    this.cinePlaying = false;
    this.cineSpeed = 1.0;
    this._animRaf = null;
    this._lastTs = 0;
    this._last2DSyncTs = 0;

    // Single shared WebGL2 renderer
    this.THREE = null;
    this.GLTFLoader = null;
    this.renderer = null;
    this.offCanvas = null;
    this.envTex = null;
    this.webglReady = false;
    this.webglPromise = null;
    this._renderPending = false;

    // Global drag state for 3D orbit or 2D pan
    this._drag = null;

    this.bindToolbarEvents();
  }

  async ensureWebGL() {
    if (this.webglReady) return true;
    if (this.webglPromise) return this.webglPromise;
    this.webglPromise = (async () => {
      try {
        const [THREE, gltfMod] = await Promise.all([
          import("../vendor/three/three.module.min.js"),
          import("../vendor/three/GLTFLoader.js"),
        ]);
        this.THREE = THREE;
        this.GLTFLoader = gltfMod.GLTFLoader;
        const off = document.createElement("canvas");
        off.width = 512;
        off.height = 512;
        this.offCanvas = off;
        const renderer = new THREE.WebGLRenderer({
          canvas: off,
          antialias: true,
          alpha: true,
          preserveDrawingBuffer: true,
          powerPreference: "high-performance",
        });
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.05;
        renderer.outputColorSpace = THREE.SRGBColorSpace;
        renderer.setClearColor(new THREE.Color(this.bgColor || "#000000"), 1.0);
        renderer.localClippingEnabled = true;
        this.renderer = renderer;
        this.envTex = buildGalleryStudioEnv(THREE, renderer);
        this.webglReady = true;
        return true;
      } catch (err) {
        console.warn("Gallery WebGL2 init failed:", err);
        return false;
      }
    })();
    return this.webglPromise;
  }

  async onEnterGalleryView() {
    await this.ensureWebGL();
    if (!this.slots.length && !this.hasInitializedShowcase) {
      this.hasInitializedShowcase = true;
      await this.loadLungNoduleShowcase(this.layoutCount);
    } else {
      this.renderGrid();
      this.requestRenderAll();
    }
  }

  setStatus(text) {
    const el = document.getElementById("gal-status-text");
    if (el) el.textContent = text;
  }

  _disposeCell3D(cs) {
    if (!cs) return;
    if (cs.modelGroup) {
      cs.modelGroup.traverse((o) => {
        if (o.isMesh) {
          o.geometry?.dispose?.();
          if (Array.isArray(o.material)) o.material.forEach((m) => m.dispose?.());
          else o.material?.dispose?.();
        }
      });
    }
    if (cs.sliceFrame) {
      cs.sliceFrame.geometry?.dispose?.();
      cs.sliceFrame.material?.dispose?.();
    }
  }

  _ensureCellState(slot) {
    let cs = this.cellStates.get(slot.slot_id);
    if (!cs) {
      const f = Array.isArray(slot.focus_voxel) && slot.focus_voxel.length === 3
        ? [...slot.focus_voxel]
        : [Math.floor(slot.shape[0] / 2), Math.floor(slot.shape[1] / 2), Math.floor(slot.shape[2] / 2)];
      cs = {
        slot,
        xyz: f,
        az: this.sharedAz,
        el: this.sharedEl,
        distScale: this.sharedDistScale,
        panX: this.sharedPanX,
        panY: this.sharedPanY,
        magnifiers: {},
        mprZoom: this.globalMprZoom,
        mprPan: { axial: { x: 0, y: 0 }, coronal: { x: 0, y: 0 }, sagittal: { x: 0, y: 0 } },
        viewModeOverride: null, // null = follow global this.viewMode
        customColor: "", // optional per-cell custom hex color override
        scene: null,
        camera: null,
        modelGroup: null,
        clipPlane: null,
        sliceFrame: null,
        bounds: null,
        fitRadius: 1.0,
        loadedPreset: "",
        loadingMesh: false,
        meshReady: false,
        meshError: "",
        sliceSeq: { axial: 0, coronal: 0, sagittal: 0 },
        sliceInFlight: { axial: false, coronal: false, sagittal: false },
        slicePending: { axial: false, coronal: false, sagittal: false },
      };
      this.cellStates.set(slot.slot_id, cs);
    } else {
      cs.slot = slot;
    }
    return cs;
  }

  _syncCellsFromServer(slots) {
    const keepIds = new Set((slots || []).map((s) => s.slot_id));
    for (const [sid, cs] of Array.from(this.cellStates.entries())) {
      if (!keepIds.has(sid)) {
        this._disposeCell3D(cs);
        this.cellStates.delete(sid);
      }
    }
    if (this.maximizedSlotId && !keepIds.has(this.maximizedSlotId)) {
      this.maximizedSlotId = null;
    }
    this.slots = slots || [];
    this.slots.forEach((s) => this._ensureCellState(s));
    this.renderGrid();
  }

  async loadLungNoduleShowcase(limit = this.layoutCount) {
    const n = Math.max(4, Math.min(8, Number(limit) || this.layoutCount || 8));
    this.setStatus(`正在从实测肺结节目录载入 ${n} 例 3D 模型...`);
    try {
      const res = await apiPost("/api/gallery/load-showcase", { limit: n }, 30000);
      this._syncCellsFromServer(res.slots || []);
      const src = res.source || "";
      this.setStatus(`已载入 ${this.slots.length} 例实测病例（来源：${src}）· 可同步旋转、一键切面播片或切换「显示图像」四分屏比对`);
      toast(`3D 渲染长廊已载入 ${this.slots.length} 例真实病例！`);
    } catch (e) {
      this.setStatus(`载入失败：${e.message}`);
      toast(e.message, true);
    }
  }

  async handleDroppedPaths(paths, opts = {}) {
    if (!paths || !paths.length) return;
    this.setStatus(`正在配对并载入 ${paths.length} 项文件/文件夹到 3D 渲染长廊...`);
    try {
      const res = await apiPost("/api/gallery/load-paths", {
        paths,
        max_slots: this.layoutCount,
        append: opts.append !== undefined ? !!opts.append : true,
        require_non_empty: false,
      }, 30000);
      this._syncCellsFromServer(res.slots || []);
      const parts = [];
      if (res.added_count) parts.push(`新增 ${res.added_count} 例 3D 标签`);
      if (res.attached_images) parts.push(`自动配对 ${res.attached_images} 例原始影像`);
      const summary = parts.length ? parts.join(" · ") : `当前共 ${this.slots.length} 例`;
      this.setStatus(`${summary} · 支持直接拖入更多图像/标签自动配对`);
      toast(`3D 渲染长廊：${summary}`);
    } catch (e) {
      this.setStatus(`载入失败：${e.message}`);
      toast(e.message, true);
    }
  }

  async clearAll() {
    this.stopAnimation();
    try {
      await apiPost("/api/gallery/remove", { clear_all: true });
      this._syncCellsFromServer([]);
      this.setStatus("3D 渲染长廊已清空 — 可同时拖入多个图像与标签，或点击「一键载入肺结节实测」");
      toast("已清空 3D 渲染长廊");
    } catch (e) {
      toast(e.message, true);
    }
  }

  async removeSlot(slotId) {
    try {
      const res = await apiPost("/api/gallery/remove", { slot_id: slotId });
      this._syncCellsFromServer(res.slots || []);
    } catch (e) {
      toast(e.message, true);
    }
  }

  setLayout(count) {
    const n = [4, 6, 8].includes(Number(count)) ? Number(count) : 8;
    this.layoutCount = n;
    document.querySelectorAll("[data-gal-layout]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.galLayout) === n);
    });
    this.renderGrid();
  }

  setViewMode(mode) {
    const valid = ["3d_only", "dual_axial", "dual_coronal", "dual_sagittal", "quad"];
    const next = valid.includes(mode) ? mode : "3d_only";
    this.viewMode = next;
    this.showImages = next !== "3d_only";
    // Clear per-cell overrides so global toggle applies cleanly to all cells
    this.cellStates.forEach((cs) => { cs.viewModeOverride = null; });
    document.querySelectorAll("[data-gal-mode]").forEach((b) => {
      b.classList.toggle("active", b.dataset.galMode === next);
    });
    const imgTools = document.getElementById("gal-img-tools");
    if (imgTools) imgTools.style.display = this.showImages ? "inline-flex" : "none";
    this.renderGrid();
  }

  setShowImages(show) {
    this.setViewMode(show ? "quad" : "3d_only");
  }

  _effectiveCellColor(slotId) {
    const cs = this.cellStates.get(slotId);
    if (cs && cs.customColor && /^#[0-9a-fA-F]{6}$/.test(cs.customColor)) {
      return cs.customColor.toUpperCase();
    }
    if (this.colorMode === "uniform" && /^#[0-9a-fA-F]{6}$/.test(this.uniformColor)) {
      return this.uniformColor.toUpperCase();
    }
    const idx = Math.max(0, this.slots.findIndex((s) => s.slot_id === slotId));
    return colorForLabelId(idx + 1, this.paletteId);
  }

  _usesPerClassColoring(slotId) {
    const cs = this.cellStates.get(slotId);
    if (!cs) return false;
    if (cs.customColor && /^#[0-9a-fA-F]{6}$/.test(cs.customColor)) return false;
    if (this.colorMode !== "by_class") return false;
    return Number(cs.slot?.labels_count || 0) > 1;
  }

  _meshHexForSlot(slotId, obj) {
    if (this._usesPerClassColoring(slotId)) {
      const lid = obj?.userData?.labelId;
      if (lid === -2001) return "#C8DCF2";
      if (typeof lid === "number" && lid > 0) {
        return colorForLabelId(lid, this.paletteId);
      }
      if (Array.isArray(obj?.userData?.memberIds) && obj.userData.memberIds.length > 0) {
        return colorForLabelId(obj.userData.memberIds[0], this.paletteId);
      }
    }
    return this._effectiveCellColor(slotId);
  }

  _applyCellColorTo3D(slotId) {
    const cs = this.cellStates.get(slotId);
    if (!cs || !cs.modelGroup) return;
    cs.modelGroup.traverse((obj) => {
      if (obj.isMesh && !obj.userData.isWireOverlay && obj.material && obj.material.color) {
        obj.material.color.set(this._meshHexForSlot(slotId, obj));
        obj.material.needsUpdate = true;
      }
    });
  }

  setBackgroundColor(hexColor) {
    const hex = typeof hexColor === "string" && /^#[0-9a-fA-F]{6}$/.test(hexColor.trim())
      ? hexColor.trim().toUpperCase()
      : "#000000";
    this.bgColor = hex;
    const r = parseInt(hex.slice(1, 3), 16) / 255;
    const g = parseInt(hex.slice(3, 5), 16) / 255;
    const b = parseInt(hex.slice(5, 7), 16) / 255;
    const isLight = 0.299 * r + 0.587 * g + 0.114 * b > 0.62;
    document.querySelectorAll("[data-gal-bg]").forEach((btn) => {
      btn.classList.toggle("active", String(btn.dataset.galBg || "").toUpperCase() === hex);
    });
    const bgInp = document.getElementById("gal-bg-color");
    if (bgInp) bgInp.value = hex;
    document.querySelectorAll(".gal-3d-wrap").forEach((el) => {
      el.style.background = hex;
    });
    document.querySelectorAll(".gal-3d-badge").forEach((el) => {
      el.style.background = isLight ? "rgba(255,255,255,0.85)" : "rgba(0,0,0,0.62)";
      el.style.color = isLight ? "#1f2328" : "rgba(235,241,248,0.88)";
      el.style.borderColor = isLight ? "rgba(31,35,40,0.22)" : "rgba(255,255,255,0.14)";
    });
    if (this.webglReady && this.renderer && this.THREE) {
      this.renderer.setClearColor(new this.THREE.Color(hex), 1.0);
      this.renderer.toneMappingExposure = isLight ? 1.10 : 1.05;
      this.cellStates.forEach((cs) => {
        if (cs.meshReady && cs.modelGroup) this._applyCellPreset(cs);
      });
      this.requestRenderAll();
    }
  }

  applyPaletteToAllCells() {
    this._visibleSlots().forEach((s) => {
      this._applyCellColorTo3D(s.slot_id);
      const inp = document.getElementById(`gal-col-${s.slot_id}`);
      if (inp) inp.value = this._effectiveCellColor(s.slot_id);
      const cs = this.cellStates.get(s.slot_id);
      if (cs && this._cellShowsImages(cs)) this._refreshCellMprAll(s.slot_id);
    });
    this.requestRenderAll();
  }

  _applyCellPreset(cs) {
    if (!cs || !cs.modelGroup || !this.THREE) return;
    const p = RENDER_MODE_MAP[this.preset] ? this.preset : "cinematic";
    const useShells = p === "cinematic" || p === "shell" || p === "vascular" || p === "xray" || p === "lesion_focus" || p === "depth" || p === "curvature";
    const isLightBg = isLightHexColor(this.bgColor);
    const clipArr = this.clipActive && cs.clipPlane ? [cs.clipPlane] : null;
    const dr = computeTightDepthRange(this.THREE, cs.camera, cs.bounds, cs.fitRadius || 1.0);
    const depthNear = dr.near;
    const depthFar = dr.far;
    const suppressed = new Set();
    let hasAnyFocusTarget = false;
    cs.modelGroup.traverse((o) => {
      if (!o.isMesh || o.userData.isWireOverlay) return;
      if (useShells && o.userData.isLungShell && Array.isArray(o.userData.memberIds)) {
        o.userData.memberIds.forEach((id) => suppressed.add(Number(id)));
      }
      if (o.userData.tier === "lesion" || o.userData.tier === "vessel") hasAnyFocusTarget = true;
    });
    cs.modelGroup.traverse((o) => {
      if (!o.isMesh || o.userData.isWireOverlay || !o.material) return;
      const isShell = Boolean(o.userData.isLungShell);
      if (isShell && !useShells) {
        o.visible = false;
        if (o.userData._wireOverlay) o.userData._wireOverlay.visible = false;
        return;
      }
      if (!isShell && suppressed.has(o.userData.labelId)) {
        o.visible = false;
        if (o.userData._wireOverlay) o.userData._wireOverlay.visible = false;
        return;
      }
      applyUnifiedPresetToMesh(this.THREE, o, {
        preset: p,
        opacityScale: 1.0,
        hasClip: this.clipActive,
        clippingPlanes: clipArr,
        isLightBg,
        ambientScale: 1.0,
        depthNear,
        depthFar,
        hasAnyFocusTarget,
      });
    });
    cs.loadedPreset = p;
  }

  setPreset(preset) {
    const next = RENDER_MODE_MAP[preset] ? preset : "cinematic";
    this.preset = next;
    document.querySelectorAll("[data-gal-preset]").forEach((b) => {
      b.classList.toggle("active", b.dataset.galPreset === this.preset);
    });
    const galSel = document.getElementById("sel-gal-preset");
    if (galSel && galSel.value !== this.preset) galSel.value = this.preset;
    // Instant client-side preset switch (zero server GLB reload!)
    let anyUnloaded = false;
    this._visibleSlots().forEach((s) => {
      const cs = this.cellStates.get(s.slot_id);
      if (cs && cs.meshReady && cs.modelGroup) {
        this._applyCellPreset(cs);
      } else {
        anyUnloaded = true;
        this._loadCellMesh(s.slot_id);
      }
    });
    if (!anyUnloaded) this.requestRenderAll();
  }

  _visibleSlots() {
    if (this.maximizedSlotId) {
      const m = this.slots.find((s) => s.slot_id === this.maximizedSlotId);
      return m ? [m] : this.slots.slice(0, this.layoutCount);
    }
    return this.slots.slice(0, this.layoutCount);
  }

  _effectiveCellViewMode(cs) {
    if (cs && cs.viewModeOverride) return cs.viewModeOverride;
    return this.viewMode || "3d_only";
  }

  _cellShowsImages(cs) {
    return this._effectiveCellViewMode(cs) !== "3d_only";
  }

  _cellVisiblePlanes(cs) {
    const m = this._effectiveCellViewMode(cs);
    if (m === "dual_axial") return ["axial"];
    if (m === "dual_coronal") return ["coronal"];
    if (m === "dual_sagittal") return ["sagittal"];
    if (m === "quad") return ["axial", "coronal", "sagittal"];
    return [];
  }

  _planePaneHtml(slot, cs, plane) {
    const meta = {
      axial:    { tag: "AX", cls: "ax", idx: cs.xyz[2] + 1, tot: slot.shape[2] },
      coronal:  { tag: "CO", cls: "co", idx: cs.xyz[1] + 1, tot: slot.shape[1] },
      sagittal: { tag: "SA", cls: "sa", idx: cs.xyz[0] + 1, tot: slot.shape[0] },
    }[plane];
    return `
      <div class="gal-pane" data-gal-plane="${plane}" data-slot="${slot.slot_id}">
        <span class="gal-pane-tag ${meta.cls}">${meta.tag}</span>
        <span class="gal-pane-idx" id="gal-idx-${slot.slot_id}-${plane}">${meta.idx}/${meta.tot}</span>
        <img id="gal-img-${slot.slot_id}-${plane}" alt="${meta.cls}" />
        <div class="gal-ch-h"></div><div class="gal-ch-v"></div>
      </div>
    `;
  }

  renderGrid() {
    const grid = document.getElementById("gal-grid");
    if (!grid) return;
    const colsCls = this.layoutCount === 4 ? "cols-2" : (this.layoutCount === 6 ? "cols-3" : "cols-4");
    grid.className = `gal-grid ${colsCls}` + (this.maximizedSlotId ? " has-max" : "");
    grid.innerHTML = "";

    const shown = this.slots.slice(0, this.layoutCount);
    for (let i = 0; i < this.layoutCount; i++) {
      const slot = shown[i];
      if (!slot) {
        const empty = document.createElement("div");
        empty.className = "gal-card is-empty";
        empty.innerHTML = `<div><div style="font-size:18px;margin-bottom:4px;">+</div><div>槽位 #${i + 1}</div><div style="font-size:10.5px;margin-top:3px;">拖入图像/标签，或点击选择</div></div>`;
        empty.addEventListener("click", async () => {
          const files = await pickMultiFiles();
          if (files.length) this.handleDroppedPaths(files, { append: true });
        });
        grid.appendChild(empty);
        continue;
      }

      const cs = this._ensureCellState(slot);
      const isMax = this.maximizedSlotId === slot.slot_id;
      const cellMode = this._effectiveCellViewMode(cs);
      const inMpr = cellMode !== "3d_only";
      const visiblePlanes = this._cellVisiblePlanes(cs);

      const card = document.createElement("div");
      card.className = "gal-card" + (isMax ? " is-max" : "");
      card.dataset.slotId = slot.slot_id;

      const cellHex = this._effectiveCellColor(slot.slot_id);
      const head = document.createElement("div");
      head.className = "gal-card-head";
      head.innerHTML = `
        <input type="color" class="gal-cell-color" id="gal-col-${slot.slot_id}" value="${cellHex}" title="点击自定义该病例 3D 与 2D 渲染颜色" />
        <span class="gal-card-title" title="${escHtml(slot.case_id)}">${escHtml(slot.case_id)}</span>
        <span class="gal-card-vol">${Number(slot.volume_ml || 0).toFixed(2)} mL</span>
        <div class="gal-card-actions">
          ${inMpr ? `<button type="button" class="mini-pill" data-act="zout" title="缩小局部画面">−</button><span class="gal-zoom-lbl" style="font-size:9.5px;min-width:28px;text-align:center;">${Math.round(cs.mprZoom * 100)}%</span><button type="button" class="mini-pill" data-act="zin" title="局部放大查看细节">+</button>` : ""}
          <select class="gal-cell-mode-sel" data-act="cell-mode" title="切换本卡片视口：仅 3D / 双屏（轴+3D、冠+3D、矢+3D）/ 四屏">
            <option value="3d_only" ${cellMode === "3d_only" ? "selected" : ""}>3D</option>
            <option value="dual_axial" ${cellMode === "dual_axial" ? "selected" : ""}>轴+3D</option>
            <option value="dual_coronal" ${cellMode === "dual_coronal" ? "selected" : ""}>冠+3D</option>
            <option value="dual_sagittal" ${cellMode === "dual_sagittal" ? "selected" : ""}>矢+3D</option>
            <option value="quad" ${cellMode === "quad" ? "selected" : ""}>四屏</option>
          </select>
          <button type="button" class="mini-pill" data-act="max" title="双击或点击放大此病例至全屏精细对比">${isMax ? "⤡" : "⤢"}</button>
          <button type="button" class="mini-pill" data-act="rm" title="从长廊移除">×</button>
        </div>
      `;

      const colInp = head.querySelector(".gal-cell-color");
      colInp?.addEventListener("click", (e) => e.stopPropagation());
      colInp?.addEventListener("input", (e) => {
        cs.customColor = String(e.target.value || "").toUpperCase();
        this._applyCellColorTo3D(slot.slot_id);
        this.requestRenderAll();
      });
      colInp?.addEventListener("change", () => {
        if (this._cellShowsImages(cs)) this._refreshCellMprAll(slot.slot_id);
      });

      head.querySelector("[data-act='rm']")?.addEventListener("click", (e) => {
        e.stopPropagation();
        this.removeSlot(slot.slot_id);
      });
      head.querySelector("[data-act='max']")?.addEventListener("click", (e) => {
        e.stopPropagation();
        this.maximizedSlotId = this.maximizedSlotId === slot.slot_id ? null : slot.slot_id;
        this.renderGrid();
      });
      const modeSel = head.querySelector("[data-act='cell-mode']");
      modeSel?.addEventListener("click", (e) => e.stopPropagation());
      modeSel?.addEventListener("change", (e) => {
        e.stopPropagation();
        cs.viewModeOverride = e.target.value;
        const imgTools = document.getElementById("gal-img-tools");
        if (imgTools && cs.viewModeOverride !== "3d_only") imgTools.style.display = "inline-flex";
        this.renderGrid();
      });
      head.querySelector("[data-act='zin']")?.addEventListener("click", (e) => {
        e.stopPropagation();
        this._setCellMprZoom(slot.slot_id, cs.mprZoom * 1.25);
      });
      head.querySelector("[data-act='zout']")?.addEventListener("click", (e) => {
        e.stopPropagation();
        this._setCellMprZoom(slot.slot_id, cs.mprZoom / 1.25);
      });

      const body = document.createElement("div");
      body.className = "gal-card-body";

      if (!inMpr) {
        body.innerHTML = `
          <div class="gal-3d-wrap" data-gal-3d="${slot.slot_id}" style="background:${this.bgColor};">
            <canvas class="gal-3d-canvas" id="gal-c3d-${slot.slot_id}"></canvas>
            <div class="gal-3d-badge" id="gal-b3d-${slot.slot_id}">${slot.has_image ? "3D · 已配对原图" : "3D · 仅标签"}</div>
            <div class="gal-loading" id="gal-ld-${slot.slot_id}" style="display:${cs.meshReady ? "none" : "flex"};">${cs.meshError || "生成 3D 建模中..."}</div>
          </div>
        `;
      } else {
        const gridCls = cellMode === "quad" ? "gal-quad" : "gal-dual";
        const planesHtml = visiblePlanes.map((pl) => this._planePaneHtml(slot, cs, pl)).join("");
        body.innerHTML = `
          <div class="${gridCls}">
            ${planesHtml}
            <div class="gal-pane" style="cursor:grab;">
              <span class="gal-pane-tag d3">3D</span>
              <div class="gal-3d-wrap" data-gal-3d="${slot.slot_id}" style="background:${this.bgColor};">
                <canvas class="gal-3d-canvas" id="gal-c3d-${slot.slot_id}"></canvas>
                <div class="gal-loading" id="gal-ld-${slot.slot_id}" style="display:${cs.meshReady ? "none" : "flex"};">${cs.meshError || "3D..."}</div>
              </div>
            </div>
          </div>
        `;
      }

      card.append(head, body);
      card.addEventListener("dblclick", (e) => {
        if (e.target.closest("button, input, select") || this.toolMode === "magnifier") return;
        this.maximizedSlotId = this.maximizedSlotId === slot.slot_id ? null : slot.slot_id;
        this.renderGrid();
      });
      grid.appendChild(card);

      this._bindCellInteractions(card, slot, cs, inMpr);
      this._loadCellMesh(slot.slot_id);
      if (inMpr) {
        this._applyCellMprTransforms(slot.slot_id);
        this._refreshCellMprAll(slot.slot_id);
      }
    }

    requestAnimationFrame(() => this.requestRenderAll());
  }

  setToolMode(mode) {
    const valid = ["orbit", "pan", "magnifier"];
    this.toolMode = valid.includes(mode) ? mode : "orbit";
    document.querySelectorAll("[data-gal-tool]").forEach((b) => {
      b.classList.toggle("active", b.dataset.galTool === this.toolMode);
    });
    const cursor3d = this.toolMode === "magnifier" ? "crosshair" : (this.toolMode === "pan" ? "move" : "grab");
    document.querySelectorAll(".gal-3d-wrap").forEach((el) => { el.style.cursor = cursor3d; });
    const hints = {
      orbit: "旋转 3D 模式：左键旋转 · 右键/中键或 Shift+左键移动(平移) 3D 模型 · 滚轮缩放",
      pan: "移动 3D 模式：左键按住直接移动(平移) 3D 模型位置（同步联动开启时全部病例一起移动）",
      magnifier: "放大镜模式：在任意横/冠/矢切片或 3D 视口上按住画框（或单击），将选中区域放大显示到右上角",
    };
    this.setStatus(hints[this.toolMode]);
  }

  _bindCellInteractions(card, slot, cs, inQuad) {
    cs.magnifiers = {};
    const wrap3d = card.querySelector(`[data-gal-3d="${slot.slot_id}"]`);
    if (wrap3d) {
      wrap3d.style.cursor = this.toolMode === "magnifier" ? "crosshair" : (this.toolMode === "pan" ? "move" : "grab");
      cs.magnifiers["3d"] = new ROIMagnifierOverlay(wrap3d, () => document.getElementById(`gal-c3d-${slot.slot_id}`));
      wrap3d.addEventListener("contextmenu", (e) => e.preventDefault());
      wrap3d.addEventListener("mousedown", (e) => {
        if (this.toolMode === "magnifier" && e.button === 0) {
          e.preventDefault();
          cs.magnifiers["3d"]?.startDraw(e.clientX, e.clientY);
          this._drag = { kind: "magnifier", slotId: slot.slot_id, magKey: "3d" };
          return;
        }
        const wantPan = e.button === 2 || e.button === 1 || (e.button === 0 && (e.shiftKey || this.toolMode === "pan"));
        if (wantPan) {
          e.preventDefault();
          this._drag = {
            kind: "pan3d",
            slotId: slot.slot_id,
            x: e.clientX,
            y: e.clientY,
            px0: this.syncOrbit ? this.sharedPanX : cs.panX,
            py0: this.syncOrbit ? this.sharedPanY : cs.panY,
          };
          return;
        }
        if (e.button !== 0) return;
        e.preventDefault();
        this._drag = {
          kind: "orbit3d",
          slotId: slot.slot_id,
          x: e.clientX,
          y: e.clientY,
          az0: this.syncOrbit ? this.sharedAz : cs.az,
          el0: this.syncOrbit ? this.sharedEl : cs.el,
        };
      });
      wrap3d.addEventListener("wheel", (e) => {
        e.preventDefault();
        const f = e.deltaY < 0 ? 0.90 : 1.11;
        if (this.syncOrbit) {
          this.sharedDistScale = clamp(this.sharedDistScale * f, 0.35, 3.2);
          this.cellStates.forEach((c) => { c.distScale = this.sharedDistScale; });
        } else {
          cs.distScale = clamp(cs.distScale * f, 0.35, 3.2);
        }
        this.requestRenderAll();
      }, { passive: false });
    }

    if (!inQuad) return;
    card.querySelectorAll(".gal-pane[data-gal-plane]").forEach((paneEl) => {
      const plane = paneEl.dataset.galPlane;
      cs.magnifiers[plane] = new ROIMagnifierOverlay(paneEl, () => document.getElementById(`gal-img-${slot.slot_id}-${plane}`));
      paneEl.addEventListener("contextmenu", (e) => e.preventDefault());
      paneEl.addEventListener("wheel", (e) => {
        e.preventDefault();
        if (e.ctrlKey) {
          const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
          this._setCellMprZoom(slot.slot_id, cs.mprZoom * factor);
          return;
        }
        const delta = e.deltaY < 0 ? 1 : -1;
        const pIdx = plane === "axial" ? 2 : (plane === "coronal" ? 1 : 0);
        cs.xyz[pIdx] = clamp(cs.xyz[pIdx] + delta, 0, slot.shape[pIdx] - 1);
        this._onCellSliceChanged(slot.slot_id, plane);
      }, { passive: false });

      paneEl.addEventListener("mousedown", (e) => {
        if (this.toolMode === "magnifier" && e.button === 0) {
          e.preventDefault();
          cs.magnifiers[plane]?.startDraw(e.clientX, e.clientY);
          this._drag = { kind: "magnifier", slotId: slot.slot_id, magKey: plane };
          return;
        }
        if (e.button === 1 || (e.button === 0 && (e.shiftKey || this.toolMode === "pan"))) {
          e.preventDefault();
          this._drag = {
            kind: "pan2d",
            slotId: slot.slot_id,
            plane,
            x: e.clientX,
            y: e.clientY,
            px0: cs.mprPan[plane].x,
            py0: cs.mprPan[plane].y,
          };
          return;
        }
        if (e.button !== 0) return;
        e.preventDefault();
        this._pickCellVoxelFromEvent(slot.slot_id, plane, paneEl, e.clientX, e.clientY);
        this._drag = { kind: "crosshair2d", slotId: slot.slot_id, plane, paneEl };
      });
    });
  }

  _pickCellVoxelFromEvent(slotId, plane, paneEl, clientX, clientY) {
    const cs = this.cellStates.get(slotId);
    if (!cs) return;
    const img = document.getElementById(`gal-img-${slotId}-${plane}`);
    const imgRect = img ? img.getBoundingClientRect() : null;
    const rect = imgRect && imgRect.width >= 2 && imgRect.height >= 2 ? imgRect : paneEl.getBoundingClientRect();
    const u = clamp((clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    const v = clamp((clientY - rect.top) / Math.max(1, rect.height), 0, 1);
    const [nx, ny, nz] = cs.slot.shape;
    if (plane === "axial") {
      cs.xyz[0] = Math.round(u * (nx - 1));
      cs.xyz[1] = Math.round((1 - v) * (ny - 1));
    } else if (plane === "coronal") {
      cs.xyz[0] = Math.round(u * (nx - 1));
      cs.xyz[2] = Math.round((1 - v) * (nz - 1));
    } else {
      cs.xyz[1] = Math.round(u * (ny - 1));
      cs.xyz[2] = Math.round((1 - v) * (nz - 1));
    }
    this._onCellSliceChanged(slotId, "all", plane);
  }

  _onCellSliceChanged(slotId, refreshPlane = "all", clickedPlane = null) {
    const cs = this.cellStates.get(slotId);
    if (!cs) return;
    const [nx, ny, nz] = cs.slot.shape;
    const elAx = document.getElementById(`gal-idx-${slotId}-axial`);
    const elCo = document.getElementById(`gal-idx-${slotId}-coronal`);
    const elSa = document.getElementById(`gal-idx-${slotId}-sagittal`);
    if (elAx) elAx.textContent = `${cs.xyz[2] + 1}/${nz}`;
    if (elCo) elCo.textContent = `${cs.xyz[1] + 1}/${ny}`;
    if (elSa) elSa.textContent = `${cs.xyz[0] + 1}/${nx}`;

    if (refreshPlane === "all") {
      this._refreshCellMprAll(slotId);
    } else {
      this._refreshCellSlice(slotId, refreshPlane);
    }
    this._updateCellCrosshairs(slotId);

    // Sync 3D anatomical slice indicator plane to the clicked slice level!
    const syncAxis = clickedPlane || (refreshPlane !== "all" ? refreshPlane : this.clipAxis);
    const axisIdx = syncAxis === "axial" ? 2 : (syncAxis === "coronal" ? 1 : 0);
    const frac = cs.xyz[axisIdx] / Math.max(1, cs.slot.shape[axisIdx] - 1);
    this._updateCell3DSliceIndicator(cs, syncAxis, frac, this.clipActive);
    this.requestRenderAll();
  }

  _setCellMprZoom(slotId, nextZoom) {
    const cs = this.cellStates.get(slotId);
    if (!cs) return;
    const nz = clamp(Number(nextZoom) || 1.0, 1.0, 5.0);
    const ratio = nz / Math.max(1.0, cs.mprZoom);
    cs.mprZoom = nz;
    ["axial", "coronal", "sagittal"].forEach((p) => {
      if (nz <= 1.0) { cs.mprPan[p].x = 0; cs.mprPan[p].y = 0; }
      else { cs.mprPan[p].x *= ratio; cs.mprPan[p].y *= ratio; }
    });
    const card = document.querySelector(`.gal-card[data-slot-id="${slotId}"]`);
    const lbl = card?.querySelector(".gal-zoom-lbl");
    if (lbl) lbl.textContent = `${Math.round(nz * 100)}%`;
    this._applyCellMprTransforms(slotId);
  }

  _applyCellMprTransforms(slotId) {
    const cs = this.cellStates.get(slotId);
    if (!cs) return;
    ["axial", "coronal", "sagittal"].forEach((plane) => {
      const img = document.getElementById(`gal-img-${slotId}-${plane}`);
      const pane = img?.closest(".gal-pane");
      if (!img || !pane) return;
      const maxX = Math.max(40, pane.clientWidth * 0.45 * cs.mprZoom);
      const maxY = Math.max(40, pane.clientHeight * 0.45 * cs.mprZoom);
      cs.mprPan[plane].x = clamp(cs.mprPan[plane].x, -maxX, maxX);
      cs.mprPan[plane].y = clamp(cs.mprPan[plane].y, -maxY, maxY);
      if (cs.mprZoom <= 1.001 && Math.abs(cs.mprPan[plane].x) < 0.5 && Math.abs(cs.mprPan[plane].y) < 0.5) {
        img.style.transform = "";
      } else {
        img.style.transform = `translate(${cs.mprPan[plane].x.toFixed(1)}px, ${cs.mprPan[plane].y.toFixed(1)}px) scale(${cs.mprZoom.toFixed(3)})`;
      }
    });
    this._updateCellCrosshairs(slotId);
    Object.values(cs.magnifiers || {}).forEach((m) => m && m.render());
  }

  _updateCellCrosshairs(slotId) {
    const cs = this.cellStates.get(slotId);
    if (!cs) return;
    const [nx, ny, nz] = cs.slot.shape;
    ["axial", "coronal", "sagittal"].forEach((plane) => {
      const img = document.getElementById(`gal-img-${slotId}-${plane}`);
      const pane = img?.closest(".gal-pane");
      if (!img || !pane) return;
      const h = pane.querySelector(".gal-ch-h");
      const v = pane.querySelector(".gal-ch-v");
      if (!h || !v) return;
      let u = 0.5, vy = 0.5;
      if (plane === "axial") {
        u = cs.xyz[0] / Math.max(1, nx - 1);
        vy = 1 - cs.xyz[1] / Math.max(1, ny - 1);
      } else if (plane === "coronal") {
        u = cs.xyz[0] / Math.max(1, nx - 1);
        vy = 1 - cs.xyz[2] / Math.max(1, nz - 1);
      } else {
        u = cs.xyz[1] / Math.max(1, ny - 1);
        vy = 1 - cs.xyz[2] / Math.max(1, nz - 1);
      }
      const pRect = pane.getBoundingClientRect();
      const iRect = img.getBoundingClientRect();
      if (iRect.width >= 2 && iRect.height >= 2 && pRect.width >= 2 && pRect.height >= 2) {
        const px = iRect.left - pRect.left + u * iRect.width;
        const py = iRect.top - pRect.top + vy * iRect.height;
        h.style.display = py >= 0 && py <= pRect.height ? "block" : "none";
        v.style.display = px >= 0 && px <= pRect.width ? "block" : "none";
        h.style.top = `${py.toFixed(1)}px`;
        v.style.left = `${px.toFixed(1)}px`;
      } else {
        h.style.top = `${vy * 100}%`;
        v.style.left = `${u * 100}%`;
      }
    });
  }

  _refreshCellMprAll(slotId) {
    const cs = this.cellStates.get(slotId);
    const planes = cs ? this._cellVisiblePlanes(cs) : ["axial", "coronal", "sagittal"];
    planes.forEach((p) => this._refreshCellSlice(slotId, p));
  }

  _refreshCellSlice(slotId, plane) {
    const cs = this.cellStates.get(slotId);
    if (!cs) return;
    if (cs.sliceInFlight[plane]) {
      cs.slicePending[plane] = true;
      return;
    }
    this._fetchCellSliceNow(slotId, plane);
  }

  _fetchCellSliceNow(slotId, plane) {
    const cs = this.cellStates.get(slotId);
    if (!cs) return;
    const img = document.getElementById(`gal-img-${slotId}-${plane}`);
    if (!img) return;
    cs.sliceInFlight[plane] = true;
    cs.slicePending[plane] = false;
    const mySeq = ++cs.sliceSeq[plane];
    const idx = plane === "axial" ? cs.xyz[2] : (plane === "coronal" ? cs.xyz[1] : cs.xyz[0]);
    const maskOnly = cs.slot.has_image ? 0 : 1;
    // When by_class coloring is active on multi-class cases (e.g. Couinaud liver 8 segments),
    // omit single-color override so backend renders every class ID with the exact matching Radiology palette LUT!
    const colorParam = this._usesPerClassColoring(slotId) ? "" : `&color=${encodeURIComponent(this._effectiveCellColor(slotId))}`;
    // Apply global CT W/L presets ONLY to CT slots; MRI/US slots retain their true auto-percentile windowing!
    const isCtSlot = String(cs.slot.modality || "CT").toUpperCase() === "CT";
    const wlQuery = isCtSlot ? `&wl=${this.globalWl}&ww=${this.globalWw}` : "";
    const url = `/api/gallery/slice?slot_id=${encodeURIComponent(slotId)}&plane=${plane}&idx=${idx}${wlQuery}&alpha=${this.globalAlpha}&mask_only=${maskOnly}&palette=${encodeURIComponent(this.paletteId)}${colorParam}`;
    const loader = new Image();
    const done = (ok) => {
      if (mySeq === cs.sliceSeq[plane] && ok) {
        const curImg = document.getElementById(`gal-img-${slotId}-${plane}`);
        if (curImg) {
          curImg.src = url;
          requestAnimationFrame(() => {
            this._updateCellCrosshairs(slotId);
            cs.magnifiers?.[plane]?.render();
          });
        }
      }
      cs.sliceInFlight[plane] = false;
      if (cs.slicePending[plane]) this._fetchCellSliceNow(slotId, plane);
    };
    loader.onload = () => done(true);
    loader.onerror = () => done(false);
    loader.src = url;
  }

  async _loadCellMesh(slotId) {
    const cs = this.cellStates.get(slotId);
    if (!cs) return;
    if (cs.meshReady && cs.loadedPreset === this.preset) {
      this.requestRenderAll();
      return;
    }
    if (cs.loadingMesh) return;
    const okGl = await this.ensureWebGL();
    if (!okGl) return;
    cs.loadingMesh = true;
    const presetAtStart = this.preset;
    const ldEl = document.getElementById(`gal-ld-${slotId}`);
    if (ldEl) { ldEl.style.display = "flex"; ldEl.textContent = "构建 3D 网格..."; }

    try {
      const resp = await fetch(`/api/gallery/mesh?slot_id=${encodeURIComponent(slotId)}&preset=${encodeURIComponent(presetAtStart)}`, { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const buf = await resp.arrayBuffer();
      const THREE = this.THREE;
      const loader = new this.GLTFLoader();
      const gltf = await new Promise((resolve, reject) => loader.parse(buf, "", resolve, reject));

      if (!this.cellStates.has(slotId)) return;
      this._disposeCell3D(cs);

      const scene = new THREE.Scene();
      scene.environment = this.envTex;
      scene.add(new THREE.HemisphereLight(0xf2f6fc, 0x364458, 0.68));
      const key = new THREE.DirectionalLight(0xfff0d8, 1.65);
      key.position.set(-2.5, 3.2, 3.0);
      scene.add(key);
      const fill = new THREE.DirectionalLight(0xd8e8ff, 0.72);
      fill.position.set(2.8, 1.2, 2.2);
      scene.add(fill);
      const rim = new THREE.DirectionalLight(0xb7d8ff, 1.05);
      rim.position.set(1.5, 2.2, -3.5);
      scene.add(rim);

      const modelGroup = new THREE.Group();
      const root = gltf.scene;
      const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 1e6);

      root.traverse((obj) => {
        if (!obj.isMesh) return;
        const extras = Object.assign({}, obj.userData || {}, obj.material?.userData || {});
        obj.userData.labelId = extras.label_id !== undefined ? Number(extras.label_id) : null;
        obj.userData.isLungShell = Boolean(extras.is_lung_shell);
        obj.userData.memberIds = Array.isArray(extras.member_ids) ? extras.member_ids.map(Number) : null;
        obj.userData.tier = String(extras.tier || "");
        obj.userData.matKey = String(extras.mat_key || "other");
        const col = new THREE.Color(this._meshHexForSlot(slotId, obj));
        const intrinsicOp = extras.op_cinematic !== undefined ? Number(extras.op_cinematic) : 1.0;
        const intrinsicTrans = intrinsicOp < 0.99;
        const mat = new THREE.MeshPhysicalMaterial({
          color: col,
          roughness: 0.42,
          metalness: 0.03,
          clearcoat: 0.22,
          clearcoatRoughness: 0.30,
          transparent: intrinsicTrans,
          opacity: intrinsicOp,
          side: intrinsicTrans ? THREE.DoubleSide : THREE.FrontSide,
          clippingPlanes: this.clipActive ? [clipPlane] : [],
          clipShadows: true,
        });
        attachUnified3DShader(THREE, mat, extras, intrinsicTrans, 1.0);
        obj.userData.baseOpacity = intrinsicOp;
        obj.userData.baseRoughness = 0.42;
        obj.userData.baseClearcoat = 0.22;
        obj.userData.baseMetalness = 0.03;
        obj.userData.opPresets = {
          cinematic: intrinsicOp,
          solid:     extras.op_solid     !== undefined ? Number(extras.op_solid)     : 1.0,
          shell:     extras.op_shell     !== undefined ? Number(extras.op_shell)     : 0.42,
          vascular:  extras.op_vascular  !== undefined ? Number(extras.op_vascular)  : 1.0,
          wireframe: extras.op_wireframe !== undefined ? Number(extras.op_wireframe) : 1.0,
        };
        obj.material = mat;
      });
      modelGroup.add(root);

      // Center & normalize scale
      const box = new THREE.Box3().setFromObject(modelGroup);
      const center = new THREE.Vector3();
      const size = new THREE.Vector3();
      box.getCenter(center);
      box.getSize(size);
      modelGroup.position.sub(center);
      const normBox = new THREE.Box3().setFromObject(modelGroup);
      const fitRadius = Math.max(0.1, size.length() * 0.52);

      // Glowing anatomical slice indicator frame (shown during slice click or cine-sweep)
      const frameGeo = new THREE.EdgesGeometry(new THREE.PlaneGeometry(1, 1));
      const frameMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.85 });
      const sliceFrame = new THREE.LineSegments(frameGeo, frameMat);
      sliceFrame.visible = false;

      scene.add(modelGroup);
      scene.add(sliceFrame);

      cs.scene = scene;
      cs.camera = new THREE.PerspectiveCamera(32, 1.0, fitRadius * 0.02, fitRadius * 40);
      cs.modelGroup = modelGroup;
      cs.clipPlane = clipPlane;
      cs.sliceFrame = sliceFrame;
      cs.bounds = normBox;
      cs.fitRadius = fitRadius;
      cs.loadedPreset = presetAtStart;
      cs.meshReady = true;
      cs.meshError = "";
      this._applyCellPreset(cs);

      if (this.clipActive) {
        this._updateCell3DSliceIndicator(cs, this.clipAxis, this.clipFrac, true);
      }
      const curLd = document.getElementById(`gal-ld-${slotId}`);
      if (curLd) curLd.style.display = "none";
      this.requestRenderAll();
    } catch (err) {
      cs.meshError = "3D 加载失败";
      const curLd = document.getElementById(`gal-ld-${slotId}`);
      if (curLd) curLd.textContent = cs.meshError;
    } finally {
      cs.loadingMesh = false;
    }
  }

  _updateCell3DSliceIndicator(cs, axis, frac01, enableClip) {
    if (!cs || !cs.bounds || !cs.clipPlane || !cs.sliceFrame || !cs.modelGroup) return;
    const THREE = this.THREE;
    const f = clamp(Number(frac01) || 0.5, 0.0, 1.0);
    const min = cs.bounds.min;
    const max = cs.bounds.max;
    const sx = Math.max(0.05, (max.x - min.x) * 1.12);
    const sy = Math.max(0.05, (max.y - min.y) * 1.12);
    const sz = Math.max(0.05, (max.z - min.z) * 1.12);
    const cfg = CINE_CFG[axis] || CINE_CFG.axial;

    if (axis === "axial") {
      const y = min.y + f * (max.y - min.y);
      cs.clipPlane.normal.set(0, cfg.flip ? 1 : -1, 0);
      cs.clipPlane.constant = cfg.flip ? -y : y;
      cs.sliceFrame.rotation.set(Math.PI / 2, 0, 0);
      cs.sliceFrame.scale.set(sx, sz, 1);
      cs.sliceFrame.position.set(0, y, 0);
    } else if (axis === "coronal") {
      const z = min.z + f * (max.z - min.z);
      cs.clipPlane.normal.set(0, 0, cfg.flip ? 1 : -1);
      cs.clipPlane.constant = cfg.flip ? -z : z;
      cs.sliceFrame.rotation.set(0, 0, 0);
      cs.sliceFrame.scale.set(sx, sy, 1);
      cs.sliceFrame.position.set(0, 0, z);
    } else {
      const x = min.x + f * (max.x - min.x);
      cs.clipPlane.normal.set(cfg.flip ? 1 : -1, 0, 0);
      cs.clipPlane.constant = cfg.flip ? -x : x;
      cs.sliceFrame.rotation.set(0, Math.PI / 2, 0);
      cs.sliceFrame.scale.set(sz, sy, 1);
      cs.sliceFrame.position.set(x, 0, 0);
    }

    cs.sliceFrame.material.color.setHex(cfg.color);
    cs.sliceFrame.visible = true;
    const planes = enableClip ? [cs.clipPlane] : [];
    cs.modelGroup.traverse((obj) => {
      if (obj.isMesh && obj.material) {
        obj.material.clippingPlanes = planes;
      }
    });
  }

  resetClippingAndCamera() {
    this.stopAnimation();
    this.clipActive = false;
    this.sharedAz = 0.42;
    this.sharedEl = 0.24;
    this.sharedDistScale = 1.0;
    this.sharedPanX = 0.0;
    this.sharedPanY = 0.0;
    this.cellStates.forEach((cs) => {
      cs.az = this.sharedAz;
      cs.el = this.sharedEl;
      cs.distScale = 1.0;
      cs.panX = 0.0;
      cs.panY = 0.0;
      Object.values(cs.magnifiers || {}).forEach((m) => m && m.clear());
      if (cs.sliceFrame) cs.sliceFrame.visible = false;
      if (cs.modelGroup) {
        cs.modelGroup.traverse((obj) => {
          if (obj.isMesh && obj.material) obj.material.clippingPlanes = [];
        });
      }
    });
    this.requestRenderAll();
  }

  requestRenderAll() {
    if (!this.webglReady || this._renderPending) return;
    this._renderPending = true;
    requestAnimationFrame(() => {
      this._renderPending = false;
      this._renderVisibleCellsNow();
    });
  }

  _renderVisibleCellsNow() {
    if (!this.webglReady || !this.renderer || !this.offCanvas) return;
    const galView = document.getElementById("view-gallery");
    if (!galView || !galView.classList.contains("active")) return;

    const visible = this._visibleSlots();
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);

    for (const slot of visible) {
      const cs = this.cellStates.get(slot.slot_id);
      if (!cs || !cs.meshReady || !cs.scene || !cs.camera) continue;
      const dstCanvas = document.getElementById(`gal-c3d-${slot.slot_id}`);
      if (!dstCanvas) continue;
      const rect = dstCanvas.getBoundingClientRect();
      const w = Math.max(64, Math.round(rect.width * dpr));
      const h = Math.max(64, Math.round(rect.height * dpr));
      if (dstCanvas.width !== w || dstCanvas.height !== h) {
        dstCanvas.width = w;
        dstCanvas.height = h;
      }
      if (this.offCanvas.width !== w || this.offCanvas.height !== h) {
        this.renderer.setSize(w, h, false);
      }

      const az = this.syncOrbit ? this.sharedAz : cs.az;
      const el = this.syncOrbit ? this.sharedEl : cs.el;
      const dist = cs.fitRadius * 3.15 * (this.syncOrbit ? this.sharedDistScale : cs.distScale);
      const px = (this.syncOrbit ? this.sharedPanX : cs.panX) * cs.fitRadius;
      const py = (this.syncOrbit ? this.sharedPanY : cs.panY) * cs.fitRadius;
      const camDirX = Math.cos(el) * Math.sin(az);
      const camDirY = Math.sin(el);
      const camDirZ = Math.cos(el) * Math.cos(az);
      // Screen-space right & up basis vectors so panning moves naturally left/right/up/down from any orbit angle!
      const rightX = Math.cos(az);
      const rightZ = -Math.sin(az);
      const upX = -Math.sin(el) * Math.sin(az);
      const upY = Math.cos(el);
      const upZ = -Math.sin(el) * Math.cos(az);
      const tx = -px * rightX + py * upX;
      const ty = py * upY;
      const tz = -px * rightZ + py * upZ;
      cs.camera.aspect = w / h;
      cs.camera.position.set(tx + dist * camDirX, ty + dist * camDirY, tz + dist * camDirZ);
      cs.camera.lookAt(tx, ty, tz);
      cs.camera.updateProjectionMatrix();

      if (this.preset === "depth" && cs.modelGroup && cs.bounds) {
        const dr = computeTightDepthRange(this.THREE, cs.camera, cs.bounds, cs.fitRadius || 1.0);
        cs.modelGroup.traverse((o) => {
          const u = o.material?.userData?.radUniforms;
          if (u) {
            u.uDepthNear.value = dr.near;
            u.uDepthFar.value = dr.far;
          }
        });
      }

      this.renderer.render(cs.scene, cs.camera);
      const ctx = dstCanvas.getContext("2d");
      if (ctx) {
        ctx.clearRect(0, 0, w, h);
        ctx.drawImage(this.offCanvas, 0, 0, w, h);
      }
      if (cs.magnifiers?.["3d"]?.hasROI()) {
        cs.magnifiers["3d"].render();
      }
    }
  }

  _ensureAnimLoop() {
    if (this._animRaf) return;
    this._lastTs = performance.now();
    const tick = (now) => {
      if (!this.autoSpin && !this.cinePlaying) {
        this._animRaf = null;
        return;
      }
      const dt = Math.min(0.1, Math.max(0.001, (now - this._lastTs) / 1000));
      this._lastTs = now;

      if (this.autoSpin) {
        this.sharedAz = (this.sharedAz + dt * 0.75) % (Math.PI * 2);
        this.cellStates.forEach((cs) => { cs.az = this.sharedAz; });
      }

      if (this.cinePlaying) {
        const cfg = CINE_CFG[this.clipAxis] || CINE_CFG.axial;
        const step = (dt * this.cineSpeed) / 7.5;
        this.clipFrac += cfg.dir * step;
        if (cfg.dir < 0 && this.clipFrac <= cfg.end) this.clipFrac = cfg.start;
        if (cfg.dir > 0 && this.clipFrac >= cfg.end) this.clipFrac = cfg.start;

        const do2DSync = now - this._last2DSyncTs >= 110;
        if (do2DSync) this._last2DSyncTs = now;

        this._visibleSlots().forEach((slot) => {
          const cs = this.cellStates.get(slot.slot_id);
          if (!cs) return;
          this._updateCell3DSliceIndicator(cs, this.clipAxis, this.clipFrac, true);
          if (do2DSync && this._cellShowsImages(cs)) {
            const pIdx = this.clipAxis === "axial" ? 2 : (this.clipAxis === "coronal" ? 1 : 0);
            const nextIdx = Math.round(this.clipFrac * Math.max(0, slot.shape[pIdx] - 1));
            if (cs.xyz[pIdx] !== nextIdx) {
              cs.xyz[pIdx] = nextIdx;
              const idxEl = document.getElementById(`gal-idx-${slot.slot_id}-${this.clipAxis}`);
              if (idxEl) idxEl.textContent = `${nextIdx + 1}/${slot.shape[pIdx]}`;
              this._refreshCellSlice(slot.slot_id, this.clipAxis);
              this._updateCellCrosshairs(slot.slot_id);
            }
          }
        });
      }

      this._renderVisibleCellsNow();
      this._animRaf = requestAnimationFrame(tick);
    };
    this._animRaf = requestAnimationFrame(tick);
  }

  stopAnimation() {
    this.autoSpin = false;
    this.cinePlaying = false;
    if (this._animRaf) {
      cancelAnimationFrame(this._animRaf);
      this._animRaf = null;
    }
    const spinBtn = document.getElementById("btn-gal-autospin");
    if (spinBtn) { spinBtn.classList.remove("active"); spinBtn.textContent = "▶ 自动旋转"; }
    const cineBtn = document.getElementById("btn-gal-cine");
    if (cineBtn) { cineBtn.classList.remove("active"); cineBtn.textContent = "▶ 同步切面播片"; }
  }

  bindToolbarEvents() {
    document.querySelectorAll("[data-gal-layout]").forEach((btn) => {
      btn.addEventListener("click", () => this.setLayout(Number(btn.dataset.galLayout)));
    });
    document.querySelectorAll("[data-gal-mode]").forEach((btn) => {
      btn.addEventListener("click", () => this.setViewMode(btn.dataset.galMode));
    });
    document.querySelectorAll("[data-gal-tool]").forEach((btn) => {
      btn.addEventListener("click", () => this.setToolMode(btn.dataset.galTool));
    });
    document.querySelectorAll("[data-gal-preset]").forEach((btn) => {
      btn.addEventListener("click", () => this.setPreset(btn.dataset.galPreset));
    });
    document.getElementById("sel-gal-preset")?.addEventListener("change", (e) => {
      this.setPreset(e.target.value);
    });
    document.getElementById("btn-gal-preset-next")?.addEventListener("click", () => {
      this.setPreset(cycleRenderModeId(this.preset, 1));
    });
    document.getElementById("sel-gal-palette")?.addEventListener("change", (e) => {
      this.paletteId = e.target.value || DEFAULT_PALETTE_ID;
      this.uniformColor = getPaletteColors(this.paletteId)[0];
      const uInp = document.getElementById("gal-uniform-color");
      if (uInp) uInp.value = this.uniformColor;
      this.cellStates.forEach((cs) => { cs.customColor = ""; });
      this.applyPaletteToAllCells();
    });
    document.querySelectorAll("[data-gal-colmode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.galColmode;
        this.colorMode = (mode === "uniform" || mode === "per_slot") ? mode : "by_class";
        document.querySelectorAll("[data-gal-colmode]").forEach((b) => b.classList.toggle("active", b === btn));
        this.cellStates.forEach((cs) => { cs.customColor = ""; });
        this.applyPaletteToAllCells();
      });
    });
    const galUniCol = document.getElementById("gal-uniform-color");
    galUniCol?.addEventListener("input", (e) => {
      this.uniformColor = String(e.target.value || "#B34636").toUpperCase();
      this.colorMode = "uniform";
      document.querySelectorAll("[data-gal-colmode]").forEach((b) => b.classList.toggle("active", b.dataset.galColmode === "uniform"));
      this.cellStates.forEach((cs) => { cs.customColor = ""; });
      this._visibleSlots().forEach((s) => {
        this._applyCellColorTo3D(s.slot_id);
        const inp = document.getElementById(`gal-col-${s.slot_id}`);
        if (inp) inp.value = this.uniformColor;
      });
      this.requestRenderAll();
    });
    galUniCol?.addEventListener("change", () => {
      this._visibleSlots().forEach((s) => {
        const cs = this.cellStates.get(s.slot_id);
        if (cs && this._cellShowsImages(cs)) this._refreshCellMprAll(s.slot_id);
      });
    });
    document.querySelectorAll("[data-gal-bg]").forEach((btn) => {
      btn.addEventListener("click", () => this.setBackgroundColor(btn.dataset.galBg));
    });
    document.getElementById("gal-bg-color")?.addEventListener("input", (e) => {
      this.setBackgroundColor(e.target.value);
    });
    document.getElementById("chk-gal-sync")?.addEventListener("change", (e) => {
      this.syncOrbit = !!e.target.checked;
    });
    document.getElementById("btn-gal-autospin")?.addEventListener("click", (e) => {
      this.autoSpin = !this.autoSpin;
      e.target.classList.toggle("active", this.autoSpin);
      e.target.textContent = this.autoSpin ? "⏸ 停止旋转" : "▶ 自动旋转";
      if (this.autoSpin) {
        this.syncOrbit = true;
        const chk = document.getElementById("chk-gal-sync");
        if (chk) chk.checked = true;
        this._ensureAnimLoop();
      }
    });

    document.querySelectorAll("[data-gal-cine-axis]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.clipAxis = btn.dataset.galCineAxis || "axial";
        document.querySelectorAll("[data-gal-cine-axis]").forEach((b) => b.classList.toggle("active", b === btn));
        const cfg = CINE_CFG[this.clipAxis] || CINE_CFG.axial;
        this.clipFrac = cfg.start;
        if (this.clipActive) {
          this._visibleSlots().forEach((s) => {
            const cs = this.cellStates.get(s.slot_id);
            if (cs) this._updateCell3DSliceIndicator(cs, this.clipAxis, this.clipFrac, true);
          });
          this.requestRenderAll();
        }
      });
    });

    document.querySelectorAll("[data-gal-cine-spd]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.cineSpeed = Number(btn.dataset.galCineSpd) || 1.0;
        document.querySelectorAll("[data-gal-cine-spd]").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    document.getElementById("btn-gal-cine")?.addEventListener("click", (e) => {
      this.cinePlaying = !this.cinePlaying;
      e.target.classList.toggle("active", this.cinePlaying);
      e.target.textContent = this.cinePlaying ? "⏸ 暂停播片" : "▶ 同步切面播片";
      if (this.cinePlaying) {
        this.clipActive = true;
        const cfg = CINE_CFG[this.clipAxis] || CINE_CFG.axial;
        this.clipFrac = cfg.start;
        this._ensureAnimLoop();
      }
    });

    document.getElementById("btn-gal-reset")?.addEventListener("click", () => {
      this.resetClippingAndCamera();
      this.setStatus("已重置所有 3D 视角与解剖剖切面");
    });

    document.querySelectorAll("[data-gal-wl]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.globalWl = Number(btn.dataset.galWl);
        this.globalWw = Math.max(1e-6, Number(btn.dataset.galWw));
        document.querySelectorAll("[data-gal-wl]").forEach((b) => b.classList.toggle("active", b === btn));
        this._visibleSlots().forEach((s) => {
          const cs = this.cellStates.get(s.slot_id);
          if (cs && this._cellShowsImages(cs)) this._refreshCellMprAll(s.slot_id);
        });
      });
    });

    document.getElementById("gal-mpr-zoom")?.addEventListener("input", (e) => {
      const pct = Number(e.target.value) || 100;
      const lbl = document.getElementById("gal-mpr-zoom-val");
      if (lbl) lbl.textContent = `${pct}%`;
      this.globalMprZoom = pct / 100;
      this._visibleSlots().forEach((s) => this._setCellMprZoom(s.slot_id, this.globalMprZoom));
    });

    document.getElementById("btn-gal-showcase")?.addEventListener("click", () => {
      this.loadLungNoduleShowcase(this.layoutCount);
    });

    document.getElementById("btn-gal-pick-files")?.addEventListener("click", async () => {
      const files = await pickMultiFiles();
      if (files.length) this.handleDroppedPaths(files, { append: true });
    });

    document.getElementById("btn-gal-pick-folder")?.addEventListener("click", async () => {
      const folder = await pickBatchFolder();
      if (folder) this.handleDroppedPaths([folder], { append: false });
    });

    document.getElementById("btn-gal-clear")?.addEventListener("click", () => this.clearAll());

    // Global mouse drag & resize handlers
    window.addEventListener("mousemove", (e) => {
      const d = this._drag;
      if (!d) return;
      const cs = this.cellStates.get(d.slotId);
      if (!cs) return;
      if (d.kind === "magnifier") {
        cs.magnifiers?.[d.magKey]?.updateDraw(e.clientX, e.clientY);
      } else if (d.kind === "pan3d") {
        const scale = 0.008 * (this.syncOrbit ? this.sharedDistScale : cs.distScale);
        const nx = clamp(d.px0 + (e.clientX - d.x) * scale, -2.5, 2.5);
        const ny = clamp(d.py0 + (e.clientY - d.y) * scale, -2.5, 2.5);
        if (this.syncOrbit) {
          this.sharedPanX = nx;
          this.sharedPanY = ny;
          this.cellStates.forEach((c) => { c.panX = nx; c.panY = ny; });
        } else {
          cs.panX = nx;
          cs.panY = ny;
        }
        this.requestRenderAll();
      } else if (d.kind === "orbit3d") {
        const dx = e.clientX - d.x;
        const dy = e.clientY - d.y;
        const nextAz = d.az0 - dx * 0.011;
        const nextEl = clamp(d.el0 + dy * 0.009, -1.45, 1.45);
        if (this.syncOrbit) {
          this.sharedAz = nextAz;
          this.sharedEl = nextEl;
          this.cellStates.forEach((c) => { c.az = nextAz; c.el = nextEl; });
        } else {
          cs.az = nextAz;
          cs.el = nextEl;
        }
        this.requestRenderAll();
      } else if (d.kind === "pan2d") {
        cs.mprPan[d.plane].x = d.px0 + (e.clientX - d.x);
        cs.mprPan[d.plane].y = d.py0 + (e.clientY - d.y);
        this._applyCellMprTransforms(d.slotId);
      } else if (d.kind === "crosshair2d") {
        this._pickCellVoxelFromEvent(d.slotId, d.plane, d.paneEl, e.clientX, e.clientY);
      }
    });

    window.addEventListener("mouseup", (e) => {
      if (this._drag && this._drag.kind === "magnifier") {
        const cs = this.cellStates.get(this._drag.slotId);
        cs?.magnifiers?.[this._drag.magKey]?.finishDraw(e.clientX, e.clientY);
      }
      this._drag = null;
    });
    window.addEventListener("blur", () => { this._drag = null; });
    window.addEventListener("resize", () => {
      this._visibleSlots().forEach((s) => this._applyCellMprTransforms(s.slot_id));
      this.requestRenderAll();
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && this.maximizedSlotId) {
        this.maximizedSlotId = null;
        this.renderGrid();
      }
    });
  }
}
