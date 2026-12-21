// Tri-Planar MPR Interactive Viewer
// Features: crosshairs, wheel slicing, click-and-drag WW/WL + Zoom + Pan tool modes,
// universal right-drag W/L, Ctrl+wheel zoom, middle-drag pan, pixel-accurate crosshair/voxel
// mapping under any zoom/pan, request coalescing, hover HUD, transparent mask toggle.
import { apiGet } from "./api.js";
import { ROIMagnifierOverlay } from "./magnifier.js";

function fmtWL(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "0";
  return Math.abs(n) < 10 ? n.toFixed(3) : String(Math.round(n));
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export class MPRViewer {
  constructor(onHudUpdate, onSliceChange) {
    this.onHudUpdate = onHudUpdate;
    this.onSliceChange = onSliceChange || (() => {});
    this.shape = null;
    this.zooms = [1, 1, 1];
    this.xyz = [0, 0, 0];
    this.wl = 40;
    this.ww = 400;
    this.defaultWl = 40;
    this.defaultWw = 400;
    this.defaultPresetId = null;
    this.activePresetId = null;
    this.alpha = 0.55;
    this.displayMode = "overlay"; // "image" | "overlay" | "mask_only"
    this.maskOnly = false;
    this.showCrosshair = true;
    this.visibleLabels = null; // null = all, Set = subset
    this.volRev = 1;

    // Interactive mouse tool mode & 2D zoom/pan transform state
    this.toolMode = "crosshair"; // "crosshair" | "wl" | "zoom" | "pan" | "magnifier"
    this.zoom = 1.0; // [0.5, 8.0]
    this.pan = {
      axial: { x: 0, y: 0 },
      coronal: { x: 0, y: 0 },
      sagittal: { x: 0, y: 0 },
    };
    this.drag = null;
    this._lastDragEndTs = 0;
    this.magnifiers = {};

    this._planeState = {
      axial: { inFlight: false, pending: false, seq: 0 },
      coronal: { inFlight: false, pending: false, seq: 0 },
      sagittal: { inFlight: false, pending: false, seq: 0 },
    };
    this.bindEvents();
    this.syncWlInputs();
    this.syncZoomControls();
  }

  wasRecentlyDragging() {
    return Date.now() - this._lastDragEndTs < 350;
  }

  setToolMode(mode) {
    const valid = ["crosshair", "wl", "zoom", "pan", "magnifier"];
    const next = valid.includes(mode) ? mode : "crosshair";
    this.toolMode = next;
    document.querySelectorAll("[data-mpr-tool]").forEach((b) => {
      b.classList.toggle("active", b.dataset.mprTool === next);
    });
    document.querySelectorAll(".vp-stage[data-plane]").forEach((st) => {
      st.dataset.tool = next;
    });
    const labels = {
      crosshair: "十字定位模式：左键点击/拖动定位 · 右键滑动调窗宽窗位 · Ctrl+滚轮缩放",
      wl: "窗宽窗位模式：左键按住左右滑调窗宽 (W)、上下滑调窗位 (L)",
      zoom: "整体缩放模式：左键按住上滑放大 / 下滑缩小（也可 Ctrl+滚轮）",
      pan: "平移模式：左键按住拖动画布查看细节",
      magnifier: "放大镜模式：在任意横/冠/矢切片或 3D 视口上按住画框（或单击），将选中区域放大显示到右上角",
    };
    if (this.onHudUpdate) this.onHudUpdate(labels[next]);
  }

  refreshMagnifiers() {
    Object.values(this.magnifiers).forEach((mag) => mag && mag.render());
  }

  clearMagnifiers() {
    Object.values(this.magnifiers).forEach((mag) => mag && mag.clear());
  }

  syncWlInputs() {
    const wwEl = document.getElementById("inp-ww");
    const wlEl = document.getElementById("inp-wl");
    if (wwEl && document.activeElement !== wwEl) wwEl.value = fmtWL(this.ww);
    if (wlEl && document.activeElement !== wlEl) wlEl.value = fmtWL(this.wl);
    this.syncCornerReadouts();
  }

  syncZoomControls() {
    const pct = Math.round(this.zoom * 100);
    const sld = document.getElementById("zoom-slider");
    const val = document.getElementById("zoom-val");
    if (sld) sld.value = String(clamp(pct, Number(sld.min) || 50, Number(sld.max) || 800));
    if (val) val.textContent = `${pct}%`;
    this.syncCornerReadouts();
  }

  syncCornerReadouts(activePlane = null) {
    const wlTxt = `W:${fmtWL(this.ww)} L:${fmtWL(this.wl)}`;
    const zmTxt = `${Math.round(this.zoom * 100)}%`;
    ["axial", "coronal", "sagittal"].forEach((plane) => {
      const el = document.getElementById(`vp-info-${plane}`);
      if (!el) return;
      if (!this.shape) {
        el.textContent = "";
        el.classList.remove("is-active");
        return;
      }
      el.textContent = `${wlTxt}  ·  ${zmTxt}`;
      el.classList.toggle("is-active", activePlane === plane);
    });
  }

  setWindowLevel(wl, ww, opts = {}) {
    const nWl = Number(wl);
    const nWw = Number(ww);
    if (Number.isFinite(nWl)) this.wl = nWl;
    if (Number.isFinite(nWw)) this.ww = Math.max(1e-6, nWw);
    if (!opts.keepPreset) this._clearPresetHighlight();
    this.syncWlInputs();
    if (this.shape) this.refreshAll();
  }

  _clampPanForPlane(plane) {
    const stage = document.querySelector(`.vp-stage[data-plane="${plane}"]`);
    const p = this.pan[plane];
    if (!stage || !p) return;
    const maxX = Math.max(80, stage.clientWidth * 0.45 * this.zoom);
    const maxY = Math.max(80, stage.clientHeight * 0.45 * this.zoom);
    p.x = clamp(p.x, -maxX, maxX);
    p.y = clamp(p.y, -maxY, maxY);
  }

  applyTransforms() {
    ["axial", "coronal", "sagittal"].forEach((plane) => {
      this._clampPanForPlane(plane);
      const img = document.getElementById(`img-${plane}`);
      if (!img) return;
      const p = this.pan[plane];
      if (Math.abs(this.zoom - 1.0) < 1e-3 && Math.abs(p.x) < 0.5 && Math.abs(p.y) < 0.5) {
        img.style.transform = "";
      } else {
        img.style.transform = `translate(${p.x.toFixed(1)}px, ${p.y.toFixed(1)}px) scale(${this.zoom.toFixed(4)})`;
      }
    });
    this.updateCrosshairs();
    this.refreshMagnifiers();
  }

  setZoom(nextZoom, activePlane = null) {
    const nz = clamp(Number(nextZoom) || 1.0, 0.5, 8.0);
    const ratio = nz / Math.max(0.5, this.zoom);
    this.zoom = nz;
    ["axial", "coronal", "sagittal"].forEach((pl) => {
      this.pan[pl].x *= ratio;
      this.pan[pl].y *= ratio;
    });
    this.applyTransforms();
    this.syncZoomControls();
    if (activePlane) this.syncCornerReadouts(activePlane);
  }

  resetView(resetWl = false) {
    this.zoom = 1.0;
    ["axial", "coronal", "sagittal"].forEach((pl) => {
      this.pan[pl].x = 0;
      this.pan[pl].y = 0;
    });
    this.applyTransforms();
    this.syncZoomControls();
    if (resetWl) {
      this.clearMagnifiers();
      this.wl = this.defaultWl;
      this.ww = Math.max(1e-6, this.defaultWw);
      const wrap = document.getElementById("wl-chips");
      if (wrap) {
        this.activePresetId = this.defaultPresetId;
        wrap.querySelectorAll(".wl-chip").forEach((b) => {
          b.classList.toggle("active", !!this.defaultPresetId && b.dataset.presetId === this.defaultPresetId);
        });
      }
      this.syncWlInputs();
      if (this.shape) this.refreshAll();
    }
  }

  setWlPresets(presets, activeWl, activeWw, defaultPresetId = null) {
    const wrap = document.getElementById("wl-chips");
    if (!wrap || !Array.isArray(presets) || !presets.length) return;
    wrap.innerHTML = "";
    let chosenId = defaultPresetId;
    if (!chosenId) {
      const tol = Math.max(Math.abs(Number(activeWw) || 1) * 0.02, 1e-4);
      const match = presets.find(
        (p) => Math.abs(Number(p.wl) - Number(activeWl)) <= tol && Math.abs(Number(p.ww) - Number(activeWw)) <= tol * 2,
      );
      chosenId = (match && match.id) || presets[0].id || presets[0].label;
    }
    this.defaultPresetId = chosenId;
    this.activePresetId = chosenId;

    presets.forEach((p, idx) => {
      const pid = p.id || `preset_${idx}`;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "wl-chip" + (pid === this.activePresetId ? " active" : "");
      btn.dataset.presetId = pid;
      btn.dataset.wl = String(p.wl);
      btn.dataset.ww = String(p.ww);
      btn.textContent = p.label;
      btn.addEventListener("click", () => {
        this.activePresetId = pid;
        wrap.querySelectorAll(".wl-chip").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.setWindowLevel(Number(p.wl), Math.max(1e-6, Number(p.ww)), { keepPreset: true });
      });
      wrap.appendChild(btn);
    });
  }

  _clearPresetHighlight() {
    this.activePresetId = null;
    const wrap = document.getElementById("wl-chips");
    if (wrap) wrap.querySelectorAll(".wl-chip").forEach((b) => b.classList.remove("active"));
  }

  setVolume(shape, zooms, wl = 40, ww = 400, wlPresets = null, defaultPresetId = null) {
    this.volRev += 1;
    this.shape = shape;
    this.zooms = zooms || [1, 1, 1];
    this.wl = Number.isFinite(Number(wl)) ? Number(wl) : 40;
    this.ww = Math.max(1e-6, Number.isFinite(Number(ww)) ? Number(ww) : 400);
    this.defaultWl = this.wl;
    this.defaultWw = this.ww;
    if (wlPresets) this.setWlPresets(wlPresets, this.wl, this.ww, defaultPresetId);
    this.xyz = [Math.floor(shape[0] / 2), Math.floor(shape[1] / 2), Math.floor(shape[2] / 2)];
    document.getElementById("sld-axial").max = Math.max(0, shape[2] - 1);
    document.getElementById("sld-coronal").max = Math.max(0, shape[1] - 1);
    document.getElementById("sld-sagittal").max = Math.max(0, shape[0] - 1);
    this.resetView(false);
    this.syncWlInputs();
    this.syncSliders();
    this.refreshAll();
  }

  syncSliders(suppress3DSync = false) {
    if (!this.shape) return;
    document.getElementById("sld-axial").value = this.xyz[2];
    document.getElementById("sld-coronal").value = this.xyz[1];
    document.getElementById("sld-sagittal").value = this.xyz[0];
    document.getElementById("idx-lbl-axial").textContent = `${this.xyz[2] + 1} / ${this.shape[2]}`;
    document.getElementById("idx-lbl-coronal").textContent = `${this.xyz[1] + 1} / ${this.shape[1]}`;
    document.getElementById("idx-lbl-sagittal").textContent = `${this.xyz[0] + 1} / ${this.shape[0]}`;
    this.updateCrosshairs();
    if (!suppress3DSync) {
      this.onSliceChange("axial", this.xyz[2] / Math.max(1, this.shape[2] - 1));
      this.onSliceChange("coronal", this.xyz[1] / Math.max(1, this.shape[1] - 1));
      this.onSliceChange("sagittal", this.xyz[0] / Math.max(1, this.shape[0] - 1));
    }
  }

  jumpToVoxel(x, y, z, opts = {}) {
    if (!this.shape) return;
    this.xyz = [
      Math.max(0, Math.min(this.shape[0] - 1, Math.round(x))),
      Math.max(0, Math.min(this.shape[1] - 1, Math.round(y))),
      Math.max(0, Math.min(this.shape[2] - 1, Math.round(z))),
    ];
    this.syncSliders(!!opts.from3D);
    this.refreshAll();
  }

  setSliceFractionFrom3D(plane, frac01) {
    if (!this.shape) return;
    const f = Math.max(0.0, Math.min(1.0, Number(frac01) || 0));
    const pIdx = plane === "axial" ? 2 : (plane === "coronal" ? 1 : 0);
    const nextSlice = Math.round(f * Math.max(0, this.shape[pIdx] - 1));
    if (this.xyz[pIdx] === nextSlice) return;
    this.xyz[pIdx] = nextSlice;
    this.syncSliders(true);
    this.refreshPlane(plane);
  }

  visibleQuery() {
    if (this.visibleLabels === null) return "";
    if (this.visibleLabels.size === 0) return "none";
    return Array.from(this.visibleLabels).join(",");
  }

  refreshPlane(plane) {
    if (!this.shape) return;
    const ps = this._planeState[plane];
    if (!ps) return;
    if (ps.inFlight) {
      ps.pending = true;
      return;
    }
    this._fetchPlaneNow(plane);
  }

  _fetchPlaneNow(plane) {
    const ps = this._planeState[plane];
    if (!ps || !this.shape) return;
    ps.inFlight = true;
    ps.pending = false;
    const mySeq = ++ps.seq;

    const idx = plane === "axial" ? this.xyz[2] : plane === "coronal" ? this.xyz[1] : this.xyz[0];
    const vis = encodeURIComponent(this.visibleQuery());
    const effAlpha = this.displayMode === "image" ? 0 : this.alpha;
    const isMaskOnly = this.displayMode === "mask_only" || this.maskOnly;
    const wlQ = Number(this.wl).toPrecision(7);
    const wwQ = Math.max(1e-6, Number(this.ww)).toPrecision(7);
    const url = `/api/slice?plane=${plane}&idx=${idx}&wl=${wlQ}&ww=${wwQ}&alpha=${effAlpha}&mask_only=${isMaskOnly ? 1 : 0}&visible=${vis}&rev=${this.volRev}`;

    const img = document.getElementById(`img-${plane}`);
    const loader = new Image();
    const done = (ok) => {
      if (mySeq === ps.seq && ok && img) {
        img.style.visibility = "visible";
        img.src = url;
        requestAnimationFrame(() => {
          this.updateCrosshairs();
          if (this.magnifiers[plane]) this.magnifiers[plane].render();
        });
      }
      ps.inFlight = false;
      if (ps.pending) {
        this._fetchPlaneNow(plane);
      }
    };
    loader.onload = () => done(true);
    loader.onerror = () => done(false);
    loader.src = url;
  }

  refreshAll() {
    this.refreshPlane("axial");
    this.refreshPlane("coronal");
    this.refreshPlane("sagittal");
  }

  clear() {
    this.volRev += 1;
    this.shape = null;
    this.xyz = [0, 0, 0];
    this.drag = null;
    this.zoom = 1.0;
    ["axial", "coronal", "sagittal"].forEach((plane) => {
      const ps = this._planeState[plane];
      if (ps) {
        ps.seq += 1;
        ps.pending = false;
      }
      this.pan[plane].x = 0;
      this.pan[plane].y = 0;
      const img = document.getElementById(`img-${plane}`);
      if (img) {
        img.style.visibility = "hidden";
        img.style.transform = "";
        img.removeAttribute("src");
      }
      const sld = document.getElementById(`sld-${plane}`);
      if (sld) {
        sld.max = "0";
        sld.value = "0";
      }
      const lbl = document.getElementById(`idx-lbl-${plane}`);
      if (lbl) lbl.textContent = "0 / 0";
      const st = document.querySelector(`.vp-stage[data-plane="${plane}"]`);
      if (st) {
        const h = st.querySelector(".crosshair-h");
        const v = st.querySelector(".crosshair-v");
        if (h) h.style.display = "none";
        if (v) v.style.display = "none";
      }
    });
    this._clearDragClasses();
    this.clearMagnifiers();
    this.syncZoomControls();
    this.syncCornerReadouts(null);
    if (this.onHudUpdate) {
      this.onHudUpdate("已清空当前页面展示 — 导入影像或启动分割后将自动跟随当前分割文件实时显示");
    }
  }

  _clientToUv(plane, stage, clientX, clientY) {
    const img = document.getElementById(`img-${plane}`);
    const imgRect = img ? img.getBoundingClientRect() : null;
    const rect = imgRect && imgRect.width >= 2 && imgRect.height >= 2 ? imgRect : stage.getBoundingClientRect();
    const u = clamp((clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    const v = clamp((clientY - rect.top) / Math.max(1, rect.height), 0, 1);
    return [u, v];
  }

  updateCrosshairs() {
    if (!this.shape) return;
    const stages = document.querySelectorAll(".vp-stage[data-plane]");
    stages.forEach((st) => {
      const h = st.querySelector(".crosshair-h");
      const v = st.querySelector(".crosshair-v");
      if (!h || !v) return;
      if (!this.showCrosshair) {
        h.style.display = "none";
        v.style.display = "none";
        return;
      }
      const p = st.dataset.plane;
      let u = 0.5, vy = 0.5;
      if (p === "axial") {
        u = this.xyz[0] / Math.max(1, this.shape[0] - 1);
        vy = 1 - this.xyz[1] / Math.max(1, this.shape[1] - 1);
      } else if (p === "coronal") {
        u = this.xyz[0] / Math.max(1, this.shape[0] - 1);
        vy = 1 - this.xyz[2] / Math.max(1, this.shape[2] - 1);
      } else {
        u = this.xyz[1] / Math.max(1, this.shape[1] - 1);
        vy = 1 - this.xyz[2] / Math.max(1, this.shape[2] - 1);
      }

      const stageRect = st.getBoundingClientRect();
      const img = document.getElementById(`img-${p}`);
      const imgRect = img ? img.getBoundingClientRect() : null;
      if (imgRect && imgRect.width >= 2 && imgRect.height >= 2 && stageRect.width >= 2 && stageRect.height >= 2) {
        const px = imgRect.left - stageRect.left + u * imgRect.width;
        const py = imgRect.top - stageRect.top + vy * imgRect.height;
        h.style.display = py >= 0 && py <= stageRect.height ? "block" : "none";
        v.style.display = px >= 0 && px <= stageRect.width ? "block" : "none";
        h.style.top = `${py.toFixed(1)}px`;
        v.style.left = `${px.toFixed(1)}px`;
      } else {
        h.style.display = "block";
        v.style.display = "block";
        h.style.top = `${vy * 100}%`;
        v.style.left = `${u * 100}%`;
      }
    });
  }

  uvToVoxel(plane, u, v) {
    const [nx, ny, nz] = this.shape;
    let [x, y, z] = this.xyz;
    if (plane === "axial") {
      x = Math.round(u * (nx - 1));
      y = Math.round((1 - v) * (ny - 1));
    } else if (plane === "coronal") {
      x = Math.round(u * (nx - 1));
      z = Math.round((1 - v) * (nz - 1));
    } else {
      y = Math.round(u * (ny - 1));
      z = Math.round((1 - v) * (nz - 1));
    }
    return [x, y, z];
  }

  _clearDragClasses() {
    document.querySelectorAll(".vp-stage[data-plane]").forEach((st) => {
      st.classList.remove("is-dragging-wl", "is-dragging-zoom", "is-dragging-pan");
    });
    this.syncCornerReadouts(null);
  }

  bindEvents() {
    ["axial", "coronal", "sagittal"].forEach((plane) => {
      const sld = document.getElementById(`sld-${plane}`);
      if (sld) {
        sld.addEventListener("input", () => {
          if (!this.shape) return;
          const v = Number(sld.value);
          if (plane === "axial") this.xyz[2] = v;
          else if (plane === "coronal") this.xyz[1] = v;
          else this.xyz[0] = v;
          this.syncSliders();
          this.refreshPlane(plane);
        });
      }

      const stage = document.querySelector(`.vp-stage[data-plane="${plane}"]`);
      if (!stage) return;
      this.magnifiers[plane] = new ROIMagnifierOverlay(stage, () => document.getElementById(`img-${plane}`));
      stage.addEventListener("contextmenu", (e) => e.preventDefault());
      stage.addEventListener("wheel", (e) => {
        if (!this.shape) return;
        e.preventDefault();
        if (e.ctrlKey) {
          const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
          this.setZoom(this.zoom * factor, plane);
          this.onHudUpdate(`2D 缩放: ${Math.round(this.zoom * 100)}%（Ctrl+滚轮 / 缩放工具拖动）`);
          return;
        }
        const delta = e.deltaY < 0 ? 1 : -1;
        if (plane === "axial") this.xyz[2] = Math.max(0, Math.min(this.shape[2] - 1, this.xyz[2] + delta));
        else if (plane === "coronal") this.xyz[1] = Math.max(0, Math.min(this.shape[1] - 1, this.xyz[1] + delta));
        else this.xyz[0] = Math.max(0, Math.min(this.shape[0] - 1, this.xyz[0] + delta));
        this.syncSliders();
        this.refreshPlane(plane);
      }, { passive: false });

      stage.addEventListener("mousedown", (e) => {
        if (!this.shape) return;
        let kind = null;
        if (e.button === 2) {
          // Right-drag ALWAYS adjusts Window Width / Window Level
          kind = "wl";
        } else if (e.button === 1) {
          // Middle-drag pans (Ctrl+middle zooms)
          kind = e.ctrlKey ? "zoom" : "pan";
        } else if (e.button === 0) {
          if (e.altKey) kind = "zoom";
          else if (e.shiftKey) kind = "pan";
          else kind = this.toolMode; // "crosshair" | "wl" | "zoom" | "pan"
        } else {
          return;
        }

        e.preventDefault();
        this.drag = {
          kind,
          plane,
          stage,
          x: e.clientX,
          y: e.clientY,
          wl0: this.wl,
          ww0: Math.max(1e-6, this.ww),
          zoom0: this.zoom,
          panX0: this.pan[plane].x,
          panY0: this.pan[plane].y,
          moved: false,
        };

        if (kind === "wl") stage.classList.add("is-dragging-wl");
        else if (kind === "zoom") stage.classList.add("is-dragging-zoom");
        else if (kind === "pan") stage.classList.add("is-dragging-pan");
        else if (kind === "magnifier") {
          this.magnifiers[plane]?.startDraw(e.clientX, e.clientY);
        } else if (kind === "crosshair") {
          const [u, v] = this._clientToUv(plane, stage, e.clientX, e.clientY);
          const [x, y, z] = this.uvToVoxel(plane, u, v);
          this.jumpToVoxel(x, y, z);
        }
      });

      stage.addEventListener("mousemove", async (e) => {
        if (!this.shape || this.drag) return;
        if (this._hoverLock) return;
        this._hoverLock = true;
        setTimeout(() => { this._hoverLock = false; }, 90);
        const [u, v] = this._clientToUv(plane, stage, e.clientX, e.clientY);
        const [x, y, z] = this.uvToVoxel(plane, u, v);
        try {
          const info = await apiGet(`/api/voxel-info?x=${x}&y=${y}&z=${z}`);
          if (info.ok) {
            const organ = info.label_id > 0 ? ` | #${info.label_id} ${info.label_zh} (${info.label_en})` : "";
            this.onHudUpdate(`体素(${x},${y},${z}) | (${info.mm.join(",")}) mm | 强度/HU: ${info.value}${organ}`);
          }
        } catch {}
      });
    });

    // Global mousemove/mouseup so click-and-drag never stalls at viewport boundaries
    window.addEventListener("mousemove", (e) => {
      const d = this.drag;
      if (!d || !this.shape) return;
      const dx = e.clientX - d.x;
      const dy = e.clientY - d.y;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) d.moved = true;

      if (d.kind === "wl") {
        // Scale-invariant WW/WL drag: horizontal = Window Width, vertical = Window Level
        const nextWw = Math.max(1e-6, d.ww0 * Math.exp(dx / 160.0));
        const nextWl = d.wl0 + (dy * d.ww0) / 260.0;
        this.setWindowLevel(nextWl, nextWw);
        this.syncCornerReadouts(d.plane);
        this.onHudUpdate(`窗宽/窗位 W ${fmtWL(this.ww)} / L ${fmtWL(this.wl)}（左右滑调窗宽 · 上下滑调窗位）`);
      } else if (d.kind === "zoom") {
        // Standard PACS zoom gesture: drag UP = zoom IN, drag DOWN = zoom OUT
        const nextZoom = clamp(d.zoom0 * Math.exp(-dy / 150.0), 0.5, 8.0);
        this.setZoom(nextZoom, d.plane);
        this.onHudUpdate(`2D 缩放: ${Math.round(this.zoom * 100)}%（上滑放大 · 下滑缩小）`);
      } else if (d.kind === "pan") {
        this.pan[d.plane].x = d.panX0 + dx;
        this.pan[d.plane].y = d.panY0 + dy;
        this.applyTransforms();
        this.syncCornerReadouts(d.plane);
        this.onHudUpdate(`画布平移 (${Math.round(this.pan[d.plane].x)}, ${Math.round(this.pan[d.plane].y)}) px · 缩放 ${Math.round(this.zoom * 100)}%`);
      } else if (d.kind === "magnifier") {
        this.magnifiers[d.plane]?.updateDraw(e.clientX, e.clientY);
      } else if (d.kind === "crosshair" && d.moved) {
        const [u, v] = this._clientToUv(d.plane, d.stage, e.clientX, e.clientY);
        const [x, y, z] = this.uvToVoxel(d.plane, u, v);
        this.jumpToVoxel(x, y, z);
      }
    });

    window.addEventListener("mouseup", (e) => {
      if (!this.drag) return;
      if (this.drag.kind === "magnifier") {
        this.magnifiers[this.drag.plane]?.finishDraw(e.clientX, e.clientY);
        this._lastDragEndTs = Date.now();
      } else if (this.drag.moved && this.drag.kind !== "crosshair") {
        this._lastDragEndTs = Date.now();
      }
      this.drag = null;
      this._clearDragClasses();
    });

    window.addEventListener("blur", () => {
      if (!this.drag) return;
      this.drag = null;
      this._clearDragClasses();
    });

    window.addEventListener("resize", () => {
      requestAnimationFrame(() => {
        this.applyTransforms();
      });
    });
  }
}
