// Publication-Grade ROI Box Magnifier (右上角画框局部放大镜)
// Allows clinicians to draw a rectangular ROI box on ANY 2D slice (Axial/Coronal/Sagittal)
// or 3D canvas and immediately display a crisp magnified Picture-in-Picture inset in the
// TOP-RIGHT corner of that viewport, connected with subtle journal-style leader lines.
// Automatically re-renders when slices scroll, WW/WL changes, palettes change, or 3D rotates.

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export class ROIMagnifierOverlay {
  /**
   * @param {HTMLElement} containerEl - Viewport element (must be position: relative; overflow: hidden)
   * @param {() => (HTMLImageElement|HTMLCanvasElement|null)} getMediaEl - Returns the live <img> or <canvas> inside containerEl
   */
  constructor(containerEl, getMediaEl) {
    this.container = containerEl;
    this.getMediaEl = getMediaEl;
    this.roi = null; // normalized [0..1] in media coordinates: { u0, v0, u1, v1 }
    this._drawing = null;

    // SVG layer for subtle publication connector lines
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "roi-mag-svg");
    svg.style.display = "none";
    this.svgEl = svg;
    this.lineA = document.createElementNS("http://www.w3.org/2000/svg", "line");
    this.lineB = document.createElementNS("http://www.w3.org/2000/svg", "line");
    this.lineA.setAttribute("class", "roi-mag-line");
    this.lineB.setAttribute("class", "roi-mag-line");
    svg.append(this.lineA, this.lineB);

    // Drawn ROI selection rectangle over the anatomy
    const box = document.createElement("div");
    box.className = "roi-mag-box";
    box.style.display = "none";
    this.boxEl = box;

    // Top-right magnified inset box
    const inset = document.createElement("div");
    inset.className = "roi-mag-inset";
    inset.style.display = "none";
    inset.innerHTML = `
      <div class="roi-mag-inset-head">
        <span class="roi-mag-zoom-tag">🔍 放大</span>
        <button type="button" class="roi-mag-close" title="关闭此放大镜框">×</button>
      </div>
      <canvas class="roi-mag-canvas"></canvas>
    `;
    this.insetEl = inset;
    this.zoomTagEl = inset.querySelector(".roi-mag-zoom-tag");
    this.canvasEl = inset.querySelector(".roi-mag-canvas");
    this.closeBtn = inset.querySelector(".roi-mag-close");
    this.closeBtn.addEventListener("mousedown", (e) => e.stopPropagation());
    this.closeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this.clear();
    });

    this.container.append(this.svgEl, this.boxEl, this.insetEl);
  }

  hasROI() {
    return this.roi !== null;
  }

  clear() {
    this.roi = null;
    this._drawing = null;
    this.boxEl.style.display = "none";
    this.insetEl.style.display = "none";
    this.svgEl.style.display = "none";
  }

  _clientToMediaUv(clientX, clientY) {
    const media = this.getMediaEl();
    const mRect = media ? media.getBoundingClientRect() : null;
    const rect = mRect && mRect.width >= 4 && mRect.height >= 4 ? mRect : this.container.getBoundingClientRect();
    const u = clamp((clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    const v = clamp((clientY - rect.top) / Math.max(1, rect.height), 0, 1);
    return [u, v];
  }

  startDraw(clientX, clientY) {
    const [u, v] = this._clientToMediaUv(clientX, clientY);
    this._drawing = { uStart: u, vStart: v, startX: clientX, startY: clientY, moved: false };
    this.roi = { u0: u, v0: v, u1: u, v1: v };
    this.render();
  }

  updateDraw(clientX, clientY) {
    if (!this._drawing) return;
    if (Math.abs(clientX - this._drawing.startX) > 4 || Math.abs(clientY - this._drawing.startY) > 4) {
      this._drawing.moved = true;
    }
    const [u, v] = this._clientToMediaUv(clientX, clientY);
    this.roi = {
      u0: Math.min(this._drawing.uStart, u),
      v0: Math.min(this._drawing.vStart, v),
      u1: Math.max(this._drawing.uStart, u),
      v1: Math.max(this._drawing.vStart, v),
    };
    this.render();
  }

  finishDraw(clientX, clientY) {
    if (!this._drawing) return;
    const d = this._drawing;
    this._drawing = null;
    const [u, v] = this._clientToMediaUv(clientX, clientY);
    let u0 = Math.min(d.uStart, u);
    let v0 = Math.min(d.vStart, v);
    let u1 = Math.max(d.uStart, u);
    let v1 = Math.max(d.vStart, v);

    // If user just clicked (or drew a tiny box < 2.5%), auto-create a clean 18%x18% ROI centered on click!
    if (!d.moved || (u1 - u0) < 0.025 || (v1 - v0) < 0.025) {
      const half = 0.09;
      const cx = clamp(u, half, 1 - half);
      const cy = clamp(v, half, 1 - half);
      u0 = cx - half;
      u1 = cx + half;
      v0 = cy - half;
      v1 = cy + half;
    }
    this.roi = { u0, v0, u1, v1 };
    this.render();
  }

  render() {
    if (!this.roi) return;
    const media = this.getMediaEl();
    if (!media) return;
    const cRect = this.container.getBoundingClientRect();
    const mRect = media.getBoundingClientRect();
    if (cRect.width < 20 || cRect.height < 20 || mRect.width < 4 || mRect.height < 4) return;

    const { u0, v0, u1, v1 } = this.roi;
    const bx = (mRect.left - cRect.left) + u0 * mRect.width;
    const by = (mRect.top - cRect.top) + v0 * mRect.height;
    const bw = Math.max(2, (u1 - u0) * mRect.width);
    const bh = Math.max(2, (v1 - v0) * mRect.height);

    // Position ROI box in container coords
    this.boxEl.style.display = "block";
    this.boxEl.style.left = `${bx.toFixed(1)}px`;
    this.boxEl.style.top = `${by.toFixed(1)}px`;
    this.boxEl.style.width = `${bw.toFixed(1)}px`;
    this.boxEl.style.height = `${bh.toFixed(1)}px`;

    // Skip inset preview only while box is still 0-width at first mousedown pixel
    if (u1 - u0 < 0.01 || v1 - v0 < 0.01) {
      this.insetEl.style.display = "none";
      this.svgEl.style.display = "none";
      return;
    }

    // Source intrinsic pixel dimensions
    const isCanvas = media.tagName === "CANVAS";
    const srcW = isCanvas ? media.width : media.naturalWidth;
    const srcH = isCanvas ? media.height : media.naturalHeight;
    if (!srcW || !srcH) return;

    const sx = clamp(u0 * srcW, 0, srcW - 1);
    const sy = clamp(v0 * srcH, 0, srcH - 1);
    const sw = clamp((u1 - u0) * srcW, 1, srcW - sx);
    const sh = clamp((v1 - v0) * srcH, 1, srcH - sy);

    // Compute crisp top-right inset dimensions (scales smoothly for both full MPR & compact Gallery panes)
    const maxInsetW = clamp(Math.round(cRect.width * 0.36), 84, 240);
    const maxInsetH = clamp(Math.round(cRect.height * 0.42), 72, 220);
    const aspect = sw / Math.max(1, sh);
    let drawW = maxInsetW;
    let drawH = Math.round(drawW / Math.max(0.25, aspect));
    if (drawH > maxInsetH) {
      drawH = maxInsetH;
      drawW = Math.round(drawH * aspect);
    }
    drawW = Math.max(64, drawW);
    drawH = Math.max(54, drawH);

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.insetEl.style.display = "flex";
    this.insetEl.style.width = `${drawW + 2}px`;
    this.canvasEl.style.width = `${drawW}px`;
    this.canvasEl.style.height = `${drawH}px`;
    const cw = Math.round(drawW * dpr);
    const ch = Math.round(drawH * dpr);
    if (this.canvasEl.width !== cw || this.canvasEl.height !== ch) {
      this.canvasEl.width = cw;
      this.canvasEl.height = ch;
    }

    const ctx = this.canvasEl.getContext("2d");
    if (ctx) {
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.clearRect(0, 0, cw, ch);
      try {
        ctx.drawImage(media, sx, sy, sw, sh, 0, 0, cw, ch);
      } catch {}
    }

    const magFactor = Math.max(drawW / Math.max(1, bw), drawH / Math.max(1, bh));
    if (this.zoomTagEl) {
      this.zoomTagEl.textContent = `🔍 ${magFactor.toFixed(1)}×`;
    }

    // Draw clean leader lines from ROI box to the top-right inset box
    const iRect = this.insetEl.getBoundingClientRect();
    const ix0 = iRect.left - cRect.left;
    const iy0 = iRect.top - cRect.top;
    const iy1 = iy0 + iRect.height;
    this.svgEl.style.display = "block";
    this.svgEl.setAttribute("viewBox", `0 0 ${cRect.width} ${cRect.height}`);
    this.lineA.setAttribute("x1", String(bx + bw));
    this.lineA.setAttribute("y1", String(by));
    this.lineA.setAttribute("x2", String(ix0));
    this.lineA.setAttribute("y2", String(iy0));
    this.lineB.setAttribute("x1", String(bx + bw));
    this.lineB.setAttribute("y1", String(by + bh));
    this.lineB.setAttribute("x2", String(ix0));
    this.lineB.setAttribute("y2", String(iy1));
  }
}
