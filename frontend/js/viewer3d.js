// Radiology-Journal-Grade 60 FPS Clinical 3D Viewer (Three.js WebGL2 PBR + VTK 9.7 Studio Fallback)
// v5.4 Performance & VR Cross-Section Slicing Upgrade:
// - On-demand rendering (0% idle GPU) + world-space shadow-map caching (shadowMap.autoUpdate = false)
//   eliminates orbit/click stutter even on 106-organ AMOS22 scenes.
// - Atomic scene swap (never blanks viewport while reloading) + 0ms client-side organ show/hide.
// - Hardware WebGL2 VR-style 3D cross-section clipping planes (Axial / Coronal / Sagittal)
//   with double-sided interior shading, glowing cut-plane frames, flip toggle & live 2D MPR sync.

import { colorForLabelId, DEFAULT_PALETTE_ID } from "./palettes.js";
import { ROIMagnifierOverlay } from "./magnifier.js";

const STUDIO_LIGHTS = [
  { az: -36, el: 44, color: 0xfff0d8, intensity: 1.75, shadow: true },  // Warm Key (cached soft shadows)
  { az: 58,  el: 18, color: 0xd8e8ff, intensity: 0.56, shadow: false }, // Cool Fill
  { az: 145, el: 34, color: 0xb7d8ff, intensity: 1.12, shadow: false }, // Studio Rim
  { az: 0,   el: 84, color: 0xffffff, intensity: 0.34, shadow: false }, // Soft Top
];

const SSS_TISSUES = new Set([
  "liver", "heart", "kidney", "spleen", "aorta", "vein",
  "pancreas", "stomach", "gallbladder", "gland", "lesion", "enhance", "brain_shell",
  "renal_tumor", "cardiac_lv", "cardiac_rv", "cardiac_myo", "cardiac_la",
  "liver_s1", "liver_s2", "liver_s3", "liver_s4", "liver_s5", "liver_s6", "liver_s7", "liver_s8",
]);

function buildDarkStudioEnvironment(THREE, renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x0b1220);

  const panels = [
    { pos: [-6,  7,  7], rot: [0.55, -0.60, 0], size: [6, 5], color: 0xfff1db, power: 2.3 },
    { pos: [ 7,  3,  6], rot: [0.25,  0.75, 0], size: [6, 5], color: 0xdceaff, power: 0.9 },
    { pos: [ 4,  5, -8], rot: [-0.4,  2.65, 0], size: [5, 4], color: 0xbbd9ff, power: 1.7 },
    { pos: [ 0,  9,  0], rot: [Math.PI / 2, 0, 0], size: [7, 7], color: 0xffffff, power: 0.65 },
    { pos: [ 0, -8,  0], rot: [-Math.PI / 2, 0, 0], size: [10, 10], color: 0x1a2436, power: 0.32 },
  ];
  for (const p of panels) {
    const geo = new THREE.PlaneGeometry(p.size[0], p.size[1]);
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(p.color).multiplyScalar(p.power),
      side: THREE.DoubleSide,
    });
    const m = new THREE.Mesh(geo, mat);
    m.position.set(p.pos[0], p.pos[1], p.pos[2]);
    m.rotation.set(p.rot[0], p.rot[1], p.rot[2]);
    envScene.add(m);
  }

  const rt = pmrem.fromScene(envScene, 0.04);
  envScene.traverse((o) => {
    o.geometry?.dispose?.();
    o.material?.dispose?.();
  });
  pmrem.dispose();
  return rt.texture;
}

const CINE_AXIS_CONFIG = {
  // 横断面：从上往下（Superior 1.0 -> Inferior 0.0）
  axial:    { start: 1.0, end: 0.0, dir: -1, defaultFlip: false, cam: [18, 28], label: "横断(上→下)" },
  // 冠状面：从前向后（Anterior 1.0 -> Posterior 0.0）
  coronal:  { start: 1.0, end: 0.0, dir: -1, defaultFlip: false, cam: [16, 8],  label: "冠状(前→后)" },
  // 矢状面：从左往右（Left 0.0 -> Right 1.0）
  sagittal: { start: 0.0, end: 1.0, dir:  1, defaultFlip: true,  cam: [38, 10], label: "矢状(左→右)" },
};
const CINE_BASE_DURATION_SEC = 8.0;

const PRESET_META = {
  cinematic: { title: "3D · 电影级", badge: "电影级 PBR" },
  solid:     { title: "3D · 实体",   badge: "实体手术" },
  shell:     { title: "3D · 透壳",   badge: "透壳解剖" },
  vascular:  { title: "3D · 血管骨", badge: "血管骨骼" },
  wireframe: { title: "3D · 网格",   badge: "三维线框" },
};

export class PBRViewer3D {
  constructor(onClipSync2D = null) {
    this.onClipSync2D = typeof onClipSync2D === "function" ? onClipSync2D : null;
    this.az = 22;
    this.el = 8;
    this.mode = "surface";
    this.preset = "cinematic"; // "cinematic" | "solid" | "shell" | "vascular"
    this.material = "pbr";
    this.ambient = 0.14;
    this.opacityScale = 1.0; // 0.05..1.0 live 3D transparency multiplier
    this.paletteId = DEFAULT_PALETTE_ID;
    this.customColors = {};
    this.bgColor = "#000000";
    this.panMode = false;
    this.magnifierMode = false;
    this.magnifierOverlay = null;
    this._magDrawing = false;
    this.engine = "vtk";
    this.visibleLabels = null;
    this.dragging = null;
    this.dragTimer = null;
    this.settleTimer = null;

    this.webglReady = false;
    this.webglFailed = false;
    this.webglInitPromise = null;
    this.THREE = null;
    this.GLTFLoader = null;
    this.renderer = null;
    this.scene = null;
    this.camera = null;
    this.controls = null;
    this.modelGroup = null;
    this.helperGroup = null;
    this.hemiLight = null;
    this.fitRadius = 1.0;
    this.modelBounds = null;
    this.lastMeshKey = "";
    this.meshLoadSeq = 0;
    this.resizeObs = null;

    // On-demand render scheduler (0% GPU when idle, 60 FPS during interaction)
    this._renderPending = false;
    this._dampingFrames = 0;
    this._isOrbiting = false;

    // VR 3D cross-section clipping state (medical Axial/Coronal/Sagittal mapped to glTF Y/Z/X)
    this.clipState = {
      axial:    { enabled: false, frac: 0.5, flip: false, color: 0x38bdf8 },
      coronal:  { enabled: false, frac: 0.5, flip: false, color: 0xa78bfa },
      sagittal: { enabled: false, frac: 0.5, flip: false, color: 0xf59e0b },
    };
    this.clipLink2D = false;
    this.clipPlanes = {};
    this.clipVisuals = {};

    // 3D Cinematic Cross-Section Cine Player (Axial Top->Down / Coronal Front->Back / Sagittal Left->Right)
    this.cine = {
      playing: false,
      axis: "axial",
      speed: 1.0, // 1.0 | 1.5 | 2.0
      loop: true,
      rafId: null,
      lastTs: 0,
      frameTick: 0,
      last2DSyncTs: 0,
    };

    this.bindEvents();
  }

  visibleQuery() {
    if (this.visibleLabels === null) return "";
    if (this.visibleLabels.size === 0) return "none";
    return Array.from(this.visibleLabels).map(Number).filter(Number.isFinite).sort((a, b) => a - b).join(",");
  }

  setBadge(text) {
    const b = document.getElementById("badge-3d-engine");
    if (b) b.textContent = text;
  }

  markShadowsDirty() {
    if (this.renderer && this.renderer.shadowMap) {
      this.renderer.shadowMap.needsUpdate = true;
    }
  }

  requestRender(dampingFrames = 0) {
    if (!this.webglReady || !this.renderer || !this.scene || !this.camera) return;
    const canvas = document.getElementById("canvas-3d");
    if (canvas && canvas.style.display === "none") return;
    if (dampingFrames > this._dampingFrames) this._dampingFrames = dampingFrames;
    if (this._renderPending) return;
    this._renderPending = true;
    requestAnimationFrame(() => {
      this._renderPending = false;
      if (!this.webglReady || !this.renderer) return;
      const c = document.getElementById("canvas-3d");
      if (c && c.style.display === "none") return;
      this.controls?.update();
      this.renderer.render(this.scene, this.camera);
      if (this.magnifierOverlay && this.magnifierOverlay.hasROI()) {
        this.magnifierOverlay.render();
      }
      if (this._isOrbiting || this._dampingFrames > 0) {
        if (!this._isOrbiting) this._dampingFrames -= 1;
        this.requestRender(0);
      }
    });
  }

  showFallbackMode() {
    const canvas = document.getElementById("canvas-3d");
    const img = document.getElementById("img-3d");
    if (canvas) canvas.style.display = "none";
    if (img) img.style.display = "block";
    const tEl = document.getElementById("vp-title-3d");
    if (tEl) tEl.textContent = this.mode === "mip" ? "3D · MIP" : (PRESET_META[this.preset]?.title || "3D · PBR");
    this.setBadge(this.mode === "mip" ? "MIP 投影" : "VTK PBR");
  }

  showWebGLMode() {
    const canvas = document.getElementById("canvas-3d");
    const img = document.getElementById("img-3d");
    if (canvas) canvas.style.display = "block";
    if (img) img.style.display = "none";
    this.syncViewportSize();
    this._updateTelemetryBadge();
    this.requestRender(2);
  }

  _updateTelemetryBadge(visStructs = null, visTris = null) {
    const meta = PRESET_META[this.preset] || PRESET_META.cinematic;
    const tEl = document.getElementById("vp-title-3d");
    if (tEl) tEl.textContent = this.mode === "mip" ? "3D · MIP" : meta.title;
    let sCount = visStructs;
    let triCount = visTris;
    if (sCount === null && this.modelGroup) {
      sCount = 0;
      triCount = 0;
      this.modelGroup.traverse((o) => {
        if (o.isMesh && o.visible && o.userData.labelId !== -2001) {
          sCount += 1;
          triCount += Number(o.userData.triCount || 0);
        }
      });
    }
    const triStr = triCount >= 1000 ? `${(triCount / 1000).toFixed(1)}k面` : `${triCount || 0}面`;
    const suffix = sCount > 0 ? ` · ${sCount}结构 · ${triStr}` : "";
    this.setBadge(`${meta.badge} · WebGL2${suffix}`);
  }

  syncViewportSize() {
    const stage = document.getElementById("stage-3d");
    if (!stage || !this.renderer || !this.camera) return;
    const rect = stage.getBoundingClientRect();
    const w = Math.max(160, Math.round(rect.width || stage.clientWidth || 400));
    const h = Math.max(160, Math.round(rect.height || stage.clientHeight || 300));
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, true);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.requestRender(1);
  }

  async ensureWebGL() {
    if (this.webglReady) return true;
    if (this.webglFailed) return false;
    if (this.webglInitPromise) return this.webglInitPromise;

    this.webglInitPromise = (async () => {
      const stage = document.getElementById("stage-3d");
      const canvas = document.getElementById("canvas-3d");
      if (!stage || !canvas) {
        this.webglFailed = true;
        return false;
      }

      try {
        const [THREE, orbitMod, gltfMod] = await Promise.all([
          import("../vendor/three/three.module.min.js"),
          import("../vendor/three/OrbitControls.js"),
          import("../vendor/three/GLTFLoader.js"),
        ]);
        this.THREE = THREE;
        this.GLTFLoader = gltfMod.GLTFLoader;

        const renderer = new THREE.WebGLRenderer({
          canvas,
          antialias: true,
          alpha: true,
          preserveDrawingBuffer: true,
          powerPreference: "high-performance",
        });
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 0.96;
        renderer.outputColorSpace = THREE.SRGBColorSpace;
        renderer.setClearColor(new THREE.Color(this.bgColor || "#000000"), 1.0);
        renderer.sortObjects = true;
        // Enable hardware WebGL2 cross-section clipping planes (VR slicing!)
        renderer.localClippingEnabled = true;
        // Cached soft shadows: rendered ONLY when geometry/visibility/clipping changes (60 FPS orbit!)
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        renderer.shadowMap.autoUpdate = false;
        renderer.shadowMap.needsUpdate = true;

        const scene = new THREE.Scene();
        scene.environment = buildDarkStudioEnvironment(THREE, renderer);

        const hemi = new THREE.HemisphereLight(0xf6efe6, 0x182030, 0.44);
        scene.add(hemi);
        this.hemiLight = hemi;

        const camera = new THREE.PerspectiveCamera(26, 1.33, 0.05, 80);
        const controls = new orbitMod.OrbitControls(camera, canvas);
        controls.enableDamping = true;
        controls.dampingFactor = 0.10;
        controls.enablePan = true;
        controls.screenSpacePanning = true;
        controls.rotateSpeed = 0.85;
        controls.zoomSpeed = 1.05;
        controls.panSpeed = 1.05;
        controls.minDistance = 0.65;
        controls.maxDistance = 18.0;
        controls.target.set(0, 0, 0);

        controls.addEventListener("start", () => {
          this._isOrbiting = true;
          this.requestRender(12);
        });
        controls.addEventListener("change", () => {
          this.requestRender(8);
        });
        controls.addEventListener("end", () => {
          this._isOrbiting = false;
          this.requestRender(20);
        });

        // World-space key light for cached shadows + camera-space rim/fill for consistent glossy highlights
        const worldRig = new THREE.Group();
        const camRig = new THREE.Group();
        STUDIO_LIGHTS.forEach((l) => {
          const dl = new THREE.DirectionalLight(l.color, l.intensity);
          const ar = (l.az * Math.PI) / 180;
          const er = (l.el * Math.PI) / 180;
          dl.position.set(
            Math.cos(er) * Math.sin(ar) * 6.5,
            Math.sin(er) * 6.5,
            Math.cos(er) * Math.cos(ar) * 6.5
          );
          if (l.shadow) {
            dl.castShadow = true;
            dl.shadow.mapSize.width = 1024;
            dl.shadow.mapSize.height = 1024;
            dl.shadow.camera.near = 1.0;
            dl.shadow.camera.far = 16.0;
            const d = 1.65;
            dl.shadow.camera.left = -d;
            dl.shadow.camera.right = d;
            dl.shadow.camera.top = d;
            dl.shadow.camera.bottom = -d;
            dl.shadow.bias = -0.0006;
            dl.shadow.normalBias = 0.020;
            dl.shadow.radius = 2.6;
            worldRig.add(dl);
          } else {
            camRig.add(dl);
          }
        });
        scene.add(worldRig);
        camera.add(camRig);
        scene.add(camera);

        this.modelGroup = new THREE.Group();
        this.helperGroup = new THREE.Group();
        scene.add(this.modelGroup);
        scene.add(this.helperGroup);

        // Initialize 3 hardware clipping planes
        this.clipPlanes = {
          axial:    new THREE.Plane(new THREE.Vector3(0, -1, 0), 10),
          coronal:  new THREE.Plane(new THREE.Vector3(0, 0, -1), 10),
          sagittal: new THREE.Plane(new THREE.Vector3(-1, 0, 0), 10),
        };
        this._initClipVisuals();

        this.renderer = renderer;
        this.scene = scene;
        this.camera = camera;
        this.controls = controls;
        this.webglReady = true;
        this.syncViewportSize();
        this.setCameraAngles(this.az, this.el);

        if (typeof ResizeObserver !== "undefined") {
          this.resizeObs = new ResizeObserver(() => this.syncViewportSize());
          this.resizeObs.observe(stage);
        }

        this.requestRender(2);
        return true;
      } catch (err) {
        console.warn("WebGL2 Three.js init fell back to VTK PNG:", err);
        this.webglFailed = true;
        return false;
      }
    })();

    return this.webglInitPromise;
  }

  _initClipVisuals() {
    if (!this.THREE || !this.helperGroup) return;
    const THREE = this.THREE;
    for (const [axis, cfg] of Object.entries(this.clipState)) {
      const grp = new THREE.Group();
      const quadGeo = new THREE.PlaneGeometry(1, 1);
      const quadMat = new THREE.MeshBasicMaterial({
        color: cfg.color,
        transparent: true,
        opacity: 0.06,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const quad = new THREE.Mesh(quadGeo, quadMat);
      const edgesGeo = new THREE.EdgesGeometry(quadGeo);
      const lineMat = new THREE.LineBasicMaterial({
        color: cfg.color,
        transparent: true,
        opacity: 0.78,
      });
      const frame = new THREE.LineSegments(edgesGeo, lineMat);
      grp.add(quad, frame);
      if (axis === "axial") grp.rotation.x = -Math.PI / 2;
      else if (axis === "sagittal") grp.rotation.y = Math.PI / 2;
      grp.visible = false;
      grp.renderOrder = 10;
      this.helperGroup.add(grp);
      this.clipVisuals[axis] = grp;
    }
  }

  _updateClippingPlanes(isCineTick = false) {
    if (!this.webglReady || !this.THREE || !this.modelBounds) return;
    const b = this.modelBounds;
    const pad = 0.04;
    const sx = Math.max(b.max.x - b.min.x, 0.1) + pad * 2;
    const sy = Math.max(b.max.y - b.min.y, 0.1) + pad * 2;
    const sz = Math.max(b.max.z - b.min.z, 0.1) + pad * 2;
    const cx = (b.min.x + b.max.x) * 0.5;
    const cy = (b.min.y + b.max.y) * 0.5;
    const cz = (b.min.z + b.max.z) * 0.5;

    const active = [];

    // Axial (medical Z Inferior->Superior => glTF Y)
    const stAx = this.clipState.axial;
    const visAx = this.clipVisuals.axial;
    if (stAx.enabled) {
      const y = b.min.y + stAx.frac * (b.max.y - b.min.y);
      const sgn = stAx.flip ? 1 : -1; // default cuts off superior half to look down into axial cross-section!
      this.clipPlanes.axial.normal.set(0, sgn, 0);
      this.clipPlanes.axial.constant = -sgn * y;
      active.push(this.clipPlanes.axial);
      if (visAx) {
        visAx.visible = true;
        visAx.position.set(cx, y, cz);
        visAx.scale.set(sx, sz, 1);
      }
    } else if (visAx) {
      visAx.visible = false;
    }

    // Coronal (medical Y Posterior->Anterior => glTF -Z)
    const stCo = this.clipState.coronal;
    const visCo = this.clipVisuals.coronal;
    if (stCo.enabled) {
      const z = b.max.z - stCo.frac * (b.max.z - b.min.z);
      const sgn = stCo.flip ? -1 : 1; // default cuts away anterior chest wall so you see inside heart/organs!
      this.clipPlanes.coronal.normal.set(0, 0, sgn);
      this.clipPlanes.coronal.constant = -sgn * z;
      active.push(this.clipPlanes.coronal);
      if (visCo) {
        visCo.visible = true;
        visCo.position.set(cx, cy, z);
        visCo.scale.set(sx, sy, 1);
      }
    } else if (visCo) {
      visCo.visible = false;
    }

    // Sagittal (medical X Left->Right => glTF X)
    const stSa = this.clipState.sagittal;
    const visSa = this.clipVisuals.sagittal;
    if (stSa.enabled) {
      const x = b.min.x + stSa.frac * (b.max.x - b.min.x);
      const sgn = stSa.flip ? 1 : -1;
      this.clipPlanes.sagittal.normal.set(sgn, 0, 0);
      this.clipPlanes.sagittal.constant = -sgn * x;
      active.push(this.clipPlanes.sagittal);
      if (visSa) {
        visSa.visible = true;
        visSa.position.set(x, cy, cz);
        visSa.scale.set(sz, sy, 1);
      }
    } else if (visSa) {
      visSa.visible = false;
    }

    const planesArr = active.length ? active : null;
    if (this.modelGroup) {
      this.modelGroup.traverse((obj) => {
        if (!obj.isMesh || !obj.material) return;
        const mat = obj.material;
        const wantDouble = active.length > 0 || Boolean(mat.transparent);
        const targetSide = wantDouble ? this.THREE.DoubleSide : this.THREE.FrontSide;
        let dirty = false;
        if ((mat.clippingPlanes?.length || 0) !== (planesArr?.length || 0)) dirty = true;
        mat.clippingPlanes = planesArr;
        mat.clipShadows = active.length > 0;
        if (mat.side !== targetSide) {
          mat.side = targetSide;
          dirty = true;
        }
        if (dirty) mat.needsUpdate = true;
      });
    }

    const clipBtn = document.getElementById("btn-3d-clip");
    if (clipBtn) clipBtn.classList.toggle("active", active.length > 0);
    if (!isCineTick || (this.cine.frameTick & 3) === 0) {
      this.markShadowsDirty();
    }
    this.requestRender(isCineTick ? 0 : 2);
  }

  _syncClipAxisDOM(axis) {
    const st = this.clipState[axis];
    if (!st) return;
    const chk = document.getElementById(`chk-clip-${axis}`);
    const sld = document.getElementById(`sld-clip-${axis}`);
    const lbl = document.getElementById(`val-clip-${axis}`);
    const flp = document.getElementById(`btn-clip-flip-${axis}`);
    const pct = Math.round(st.frac * 100);
    if (chk) chk.checked = Boolean(st.enabled);
    if (sld) sld.value = String(pct);
    if (lbl) lbl.textContent = `${pct}%`;
    if (flp) flp.classList.toggle("active", Boolean(st.flip));
  }

  _updateCineUI() {
    const { playing, axis, speed } = this.cine;
    const topBtn = document.getElementById("btn-3d-cine");
    if (topBtn) {
      topBtn.classList.toggle("active", playing);
      topBtn.textContent = playing ? `⏸ ${speed}×` : "▶ 播片";
    }
    const mainBtn = document.getElementById("btn-cine-toggle");
    if (mainBtn) {
      mainBtn.classList.toggle("active", playing);
      mainBtn.textContent = playing ? "⏸ 暂停" : "▶ 播放";
    }
    for (const ax of ["axial", "coronal", "sagittal"]) {
      const rowBtn = document.getElementById(`btn-cine-${ax}`);
      if (rowBtn) {
        const isThis = playing && axis === ax;
        rowBtn.classList.toggle("active", isThis);
        rowBtn.textContent = isThis ? "⏸" : "▶";
      }
    }
    document.querySelectorAll("[data-cine-axis]").forEach((b) => {
      b.classList.toggle("active", b.dataset.cineAxis === axis);
    });
    document.querySelectorAll("[data-cine-speed]").forEach((b) => {
      b.classList.toggle("active", Math.abs(Number(b.dataset.cineSpeed) - speed) < 0.05);
    });
  }

  setCineSpeed(speedVal) {
    const s = Number(speedVal);
    if (![1, 1.5, 2].includes(s)) return;
    this.cine.speed = s;
    this._updateCineUI();
  }

  setCineAxis(axis, autoStartIfPlaying = true) {
    if (!CINE_AXIS_CONFIG[axis]) return;
    const prevAxis = this.cine.axis;
    this.cine.axis = axis;
    this._updateCineUI();
    if (this.cine.playing && autoStartIfPlaying && prevAxis !== axis) {
      this.startCine(axis, { resetToStart: true, alignCamera: true });
    }
  }

  startCine(axis = this.cine.axis, opts = {}) {
    const cfg = CINE_AXIS_CONFIG[axis] || CINE_AXIS_CONFIG.axial;
    const prevAxis = this.cine.axis;
    const wasEnabled = Boolean(this.clipState[axis]?.enabled);
    this.cine.axis = axis;

    if (!this.webglReady || !this.modelBounds) {
      this._updateCineUI();
      return;
    }

    // Ensure WebGL surface mode (exit MIP if active)
    if (this.mode === "mip") {
      this.mode = "surface";
      document.getElementById("btn-3d-mip")?.classList.remove("active");
      this.refresh(false);
    }

    // Focus cleanly on the selected sweep plane
    for (const ax of ["axial", "coronal", "sagittal"]) {
      this.clipState[ax].enabled = ax === axis;
      if (ax === axis) {
        if (opts.resetToStart || prevAxis !== axis || !wasEnabled) {
          this.clipState[ax].flip = cfg.defaultFlip;
        }
        const atEnd = cfg.dir < 0 ? (this.clipState[ax].frac <= 0.015) : (this.clipState[ax].frac >= 0.985);
        if (opts.resetToStart || prevAxis !== axis || atEnd) {
          this.clipState[ax].frac = cfg.start;
        }
      }
      this._syncClipAxisDOM(ax);
    }

    if (opts.alignCamera !== false && this.webglReady && this.modelBounds) {
      this.setCameraAngles(cfg.cam[0], cfg.cam[1]);
    }
    this._updateClippingPlanes(false);

    if (this.cine.rafId) {
      cancelAnimationFrame(this.cine.rafId);
      this.cine.rafId = null;
    }
    this.cine.playing = true;
    this.cine.lastTs = performance.now();
    this.cine.frameTick = 0;
    this.cine.last2DSyncTs = 0;
    this._updateCineUI();

    const tick = (now) => {
      if (!this.cine.playing) return;
      const dt = Math.min(0.05, Math.max(0.0, (now - this.cine.lastTs) / 1000));
      this.cine.lastTs = now;
      this.cine.frameTick += 1;

      const curAxis = this.cine.axis;
      const curCfg = CINE_AXIS_CONFIG[curAxis];
      const st = this.clipState[curAxis];
      if (!st || !curCfg) {
        this.stopCine();
        return;
      }

      const delta = (dt * this.cine.speed) / CINE_BASE_DURATION_SEC;
      let nextFrac = st.frac + curCfg.dir * delta;
      const reachedEnd = curCfg.dir < 0 ? nextFrac <= curCfg.end : nextFrac >= curCfg.end;

      if (reachedEnd) {
        if (this.cine.loop) {
          nextFrac = curCfg.start;
        } else {
          st.frac = curCfg.end;
          this._syncClipAxisDOM(curAxis);
          this._updateClippingPlanes(false);
          // stopCine() performs the single authoritative final 2D sync
          this.stopCine();
          return;
        }
      }

      st.frac = Math.max(0.0, Math.min(1.0, nextFrac));
      this._syncClipAxisDOM(curAxis);
      this._updateClippingPlanes(true);

      if (this.clipLink2D && this.onClipSync2D && (now - this.cine.last2DSyncTs) >= 90) {
        this.cine.last2DSyncTs = now;
        this.onClipSync2D(curAxis, st.frac);
      }

      this.cine.rafId = requestAnimationFrame(tick);
    };

    this.cine.rafId = requestAnimationFrame(tick);
  }

  stopCine() {
    if (this.cine.rafId) {
      cancelAnimationFrame(this.cine.rafId);
      this.cine.rafId = null;
    }
    if (this.cine.playing) {
      this.cine.playing = false;
      const curSt = this.clipState[this.cine.axis];
      if (this.clipLink2D && this.onClipSync2D && curSt && curSt.enabled) {
        this.onClipSync2D(this.cine.axis, curSt.frac);
      }
      this.markShadowsDirty();
      this.requestRender(2);
    }
    this._updateCineUI();
  }

  toggleCine(axis = this.cine.axis) {
    if (this.cine.playing && this.cine.axis === axis) {
      this.stopCine();
    } else {
      const switching = this.cine.axis !== axis;
      this.startCine(axis, { resetToStart: switching, alignCamera: switching || !this.clipState[axis]?.enabled });
    }
  }

  /** Called by 2D MPR viewer when user drags Axial/Coronal/Sagittal while '联动 2D' is on. */
  syncSliceFraction(plane, frac01) {
    if (!this.clipLink2D) return;
    if (this.cine.playing && this.cine.axis === plane) return;
    const st = this.clipState[plane];
    if (!st || !st.enabled) return;
    const f = Math.max(0.0, Math.min(1.0, Number(frac01) || 0));
    st.frac = f;
    const sld = document.getElementById(`sld-clip-${plane}`);
    const lbl = document.getElementById(`val-clip-${plane}`);
    const pct = Math.round(f * 100);
    if (sld) sld.value = String(pct);
    if (lbl) lbl.textContent = `${pct}%`;
    this._updateClippingPlanes();
  }

  resetClipping() {
    this.stopCine();
    for (const axis of ["axial", "coronal", "sagittal"]) {
      this.clipState[axis].enabled = false;
      this.clipState[axis].frac = 0.5;
      this.clipState[axis].flip = false;
      const chk = document.getElementById(`chk-clip-${axis}`);
      const sld = document.getElementById(`sld-clip-${axis}`);
      const lbl = document.getElementById(`val-clip-${axis}`);
      const flp = document.getElementById(`btn-clip-flip-${axis}`);
      if (chk) chk.checked = false;
      if (sld) sld.value = "50";
      if (lbl) lbl.textContent = "50%";
      if (flp) flp.classList.remove("active");
    }
    this._updateClippingPlanes();
  }

  fitCameraToGroup() {
    if (!this.THREE || !this.modelGroup || !this.camera || !this.controls) return;
    this.modelGroup.position.set(0, 0, 0);
    this.modelGroup.updateMatrixWorld(true);
    const box = new this.THREE.Box3().setFromObject(this.modelGroup);
    if (box.isEmpty()) return;
    const center = new this.THREE.Vector3();
    const sphere = new this.THREE.Sphere();
    box.getCenter(center);
    box.getBoundingSphere(sphere);
    this.modelGroup.position.sub(center);
    this.modelGroup.updateMatrixWorld(true);
    this.modelBounds = new this.THREE.Box3().setFromObject(this.modelGroup);
    this.fitRadius = Math.max(sphere.radius, 0.25);
    this._updateClippingPlanes();
    this.setCameraAngles(this.az, this.el);
  }

  setCameraAngles(azDeg, elDeg) {
    this.az = azDeg;
    this.el = elDeg;
    if (this.webglReady && this.camera && this.controls) {
      const fovRad = (this.camera.fov * Math.PI) / 180;
      const aspect = Math.max(this.camera.aspect || 1.33, 0.5);
      const halfV = Math.sin(fovRad * 0.5);
      const halfH = Math.sin(Math.atan(Math.tan(fovRad * 0.5) * aspect));
      const dist = (this.fitRadius / Math.min(halfV, halfH)) * 1.06;
      const az = (azDeg * Math.PI) / 180;
      const el = (elDeg * Math.PI) / 180;
      this.camera.position.set(
        -dist * Math.cos(el) * Math.sin(az),
        dist * Math.sin(el),
        -dist * Math.cos(el) * Math.cos(az)
      );
      this.controls.target.set(0, 0, 0);
      this.controls.update();
      this.requestRender(2);
    }
  }

  applyAmbientIntensity() {
    const scale = Math.max(0.25, Math.min(1.8, this.ambient / 0.14));
    if (this.hemiLight) this.hemiLight.intensity = 0.44 * scale;
    if (this.modelGroup) {
      this.modelGroup.traverse((obj) => {
        if (obj.isMesh && obj.material && "envMapIntensity" in obj.material) {
          obj.material.envMapIntensity = 0.85 * scale;
        }
      });
    }
    this.requestRender(1);
  }

  /** Instant 0ms 60 FPS 3D opacity scrubbing (0.05 .. 1.0). */
  setPanMode(enabled) {
    this.panMode = !!enabled;
    const btn = document.getElementById("btn-3d-pan");
    if (btn) btn.classList.toggle("active", this.panMode);
    const stage = document.getElementById("stage-3d");
    if (stage && !this.magnifierMode) {
      stage.style.cursor = this.panMode ? "move" : "grab";
    }
    if (this.controls && this.THREE) {
      this.controls.enablePan = true;
      this.controls.screenSpacePanning = true;
      this.controls.mouseButtons = {
        LEFT: this.panMode ? this.THREE.MOUSE.PAN : this.THREE.MOUSE.ROTATE,
        MIDDLE: this.THREE.MOUSE.DOLLY,
        RIGHT: this.panMode ? this.THREE.MOUSE.ROTATE : this.THREE.MOUSE.PAN,
      };
    }
  }

  togglePanMode() {
    this.setPanMode(!this.panMode);
    return this.panMode;
  }

  setMagnifierMode(enabled) {
    this.magnifierMode = !!enabled;
    const stage = document.getElementById("stage-3d");
    if (stage) {
      stage.style.cursor = this.magnifierMode ? "crosshair" : (this.panMode ? "move" : "grab");
    }
    if (this.controls) {
      this.controls.enabled = !this.magnifierMode;
    }
  }

  clearMagnifier() {
    if (this.magnifierOverlay) this.magnifierOverlay.clear();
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
    const stage = document.getElementById("stage-3d");
    if (stage) {
      stage.style.background = hex;
    }
    const badge = document.getElementById("badge-3d-engine");
    if (badge) {
      badge.style.background = isLight ? "rgba(255,255,255,0.85)" : "";
      badge.style.color = isLight ? "#1f2328" : "";
      badge.style.borderColor = isLight ? "rgba(31,35,40,0.22)" : "";
    }
    if (this.webglReady && this.renderer && this.THREE) {
      this.renderer.setClearColor(new this.THREE.Color(hex), 1.0);
      this.renderer.toneMappingExposure = isLight ? 1.04 : 0.96;
      this.requestRender(2);
    }
  }

  setPalette(paletteId, customColors = {}) {
    this.paletteId = paletteId || DEFAULT_PALETTE_ID;
    this.customColors = { ...(customColors || {}) };
    this.applyColorsToScene();
  }

  applyColorsToScene() {
    if (!this.webglReady || !this.modelGroup) return;
    this.modelGroup.traverse((obj) => {
      if (!obj.isMesh || !obj.material || !obj.material.color) return;
      const lid = obj.userData.labelId;
      if (lid === -2001) return; // keep brain context shell neutral translucent
      if (typeof lid === "number" && lid > 0) {
        const hex = colorForLabelId(lid, this.paletteId, this.customColors);
        obj.material.color.set(hex);
        if (obj.material.emissive && obj.material.emissiveIntensity > 0) {
          obj.material.emissive.set(hex).multiplyScalar(0.18);
        }
        obj.material.needsUpdate = true;
      } else if (Array.isArray(obj.userData.memberIds) && obj.userData.memberIds.length > 0) {
        const hex = colorForLabelId(obj.userData.memberIds[0], this.paletteId, this.customColors);
        obj.material.color.set(hex);
        obj.material.needsUpdate = true;
      }
    });
    this.markShadowsDirty();
    this.requestRender(2);
  }

  /**
   * Unified instant next-frame preset + organ visibility + opacity application.
   * Implements exact backend parity for all 5 presets (cinematic/solid/shell/vascular/wireframe)
   * with ZERO network requests and ZERO GLB reloads.
   */
  applyPresetAndVisibility(updateShadows = true) {
    if (!this.webglReady || !this.THREE || !this.modelGroup) return;
    const preset = PRESET_META[this.preset] ? this.preset : "cinematic";
    const normSet = this.visibleLabels;
    const hasClip = Object.values(this.clipState).some((c) => c.enabled);
    const useShells = preset === "cinematic" || preset === "shell" || preset === "vascular";
    const isWire = preset === "wireframe";

    // Pass 1: Determine active unioned lung shells and which individual member lobes they suppress
    const suppressedLobes = new Set();
    const activeShellIds = new Set();
    if (useShells) {
      this.modelGroup.traverse((obj) => {
        if (!obj.isMesh || !obj.userData.isLungShell) return;
        const members = obj.userData.memberIds;
        if (!Array.isArray(members) || members.length === 0) return;
        const allSelected = normSet === null || members.every((id) => normSet.has(Number(id)));
        if (allSelected) {
          activeShellIds.add(obj.userData.labelId);
          members.forEach((id) => suppressedLobes.add(Number(id)));
        }
      });
    }

    // Pass 2: Apply exact per-mesh visibility, preset opacity, clearcoat/wireframe & shading flags
    let visStructs = 0;
    let visTris = 0;
    this.modelGroup.traverse((obj) => {
      if (!obj.isMesh || !obj.material) return;
      const lid = obj.userData.labelId;
      const isShell = Boolean(obj.userData.isLungShell);
      const isCtx = lid === -2001;

      if (isShell) {
        if (!activeShellIds.has(lid)) {
          obj.visible = false;
          return;
        }
      } else if (suppressedLobes.has(lid)) {
        obj.visible = false;
        return;
      } else if (isCtx) {
        if (normSet !== null && normSet.size === 0) {
          obj.visible = false;
          return;
        }
      } else if (typeof lid === "number" && lid > 0) {
        if (normSet !== null && !normSet.has(lid)) {
          obj.visible = false;
          return;
        }
      }

      const opMap = obj.userData.opPresets || {};
      let baseOp = opMap[preset];
      if (baseOp === undefined || baseOp === null) {
        if (preset === "solid" || preset === "wireframe") baseOp = 1.0;
        else if (preset === "shell") baseOp = obj.userData.tier === "vessel" || obj.userData.tier === "lesion" ? 1.0 : 0.28;
        else if (preset === "vascular") baseOp = (obj.userData.tier === "vessel" || obj.userData.tier === "lesion" || obj.userData.tier === "bone") ? 1.0 : 0.0;
        else baseOp = Number(obj.userData.baseOpacity ?? 1.0);
      }
      if (obj.userData.singleBrainOnly && obj.userData.matKey === "brain_shell" && preset === "cinematic") {
        baseOp = 0.94;
      }
      if (baseOp <= 0.005) {
        obj.visible = false;
        return;
      }

      obj.visible = true;
      const effOp = isWire ? 0.92 : Math.max(0.04, Math.min(1.0, Number(baseOp) * this.opacityScale));
      const wantTrans = !isWire && effOp < 0.99;
      const wantSide = (wantTrans || hasClip || isWire) ? this.THREE.DoubleSide : this.THREE.FrontSide;
      const mat = obj.material;
      let dirty = false;
      if (mat.wireframe !== isWire) {
        mat.wireframe = isWire;
        dirty = true;
      }
      if (mat.transparent !== wantTrans) {
        mat.transparent = wantTrans;
        mat.depthWrite = !wantTrans;
        dirty = true;
      }
      if (mat.side !== wantSide) {
        mat.side = wantSide;
        dirty = true;
      }
      mat.opacity = effOp;
      mat.roughness = isWire ? 0.65 : Number(obj.userData.baseRoughness ?? 0.38);
      if ("clearcoat" in mat) {
        mat.clearcoat = isWire ? 0.0 : Number(obj.userData.baseClearcoat ?? 0.28);
      }
      if (dirty) mat.needsUpdate = true;
      obj.castShadow = !isWire && !wantTrans && effOp > 0.65;
      obj.renderOrder = wantTrans ? (obj.userData.matKey === "context_brain" ? 3 : 2) : 0;

      if (!isCtx) {
        visStructs += 1;
        visTris += Number(obj.userData.triCount || 0);
      }
    });

    this._updateTelemetryBadge(visStructs, visTris);
    if (updateShadows) this.markShadowsDirty();
    this.requestRender(2);
  }

  setPreset(preset) {
    const next = PRESET_META[preset] ? preset : "cinematic";
    this.preset = next;
    this.mode = "surface";
    document.querySelectorAll("[data-preset]").forEach((b) => {
      b.classList.toggle("active", b.dataset.preset === next);
    });
    document.getElementById("btn-3d-mip")?.classList.remove("active");
    if (this.webglReady && this.modelGroup && this.modelGroup.children.length > 0) {
      this.showWebGLMode();
      this.applyPresetAndVisibility(true);
    } else {
      this.refresh(false, false);
    }
  }

  setOpacityScale(scale01) {
    this.opacityScale = Math.max(0.05, Math.min(1.0, Number(scale01) || 1.0));
    const sld = document.getElementById("sld-3d-opacity");
    const lbl = document.getElementById("val-3d-opacity");
    const pct = Math.round(this.opacityScale * 100);
    if (sld && Math.abs(Number(sld.value) - pct) >= 1) sld.value = String(pct);
    if (lbl) lbl.textContent = `${pct}%`;

    if (this.webglReady && this.mode !== "mip" && this.modelGroup && this.modelGroup.children.length > 0) {
      this.applyPresetAndVisibility(true);
    } else if (!this.webglReady || this.mode === "mip") {
      this.scheduleDragAndSettle();
    }
  }

  /**
   * Instant next-frame organ show/hide synchronized with 2D checkboxes!
   * All individual lobes and unioned lung shells live in the superset GLB -> zero server rebuilds.
   */
  syncVisibleLabels(visibleSet) {
    const normSet = visibleSet === null ? null : new Set(Array.from(visibleSet).map(Number).filter(Number.isFinite));
    this.visibleLabels = normSet;
    if (!this.webglReady || this.mode === "mip" || !this.modelGroup || this.modelGroup.children.length === 0) {
      this.refresh(false, false);
      return;
    }
    this.applyPresetAndVisibility(true);
  }

  clearScene() {
    if (!this.modelGroup) return;
    while (this.modelGroup.children.length > 0) {
      const ch = this.modelGroup.children.pop();
      ch.traverse?.((o) => {
        o.geometry?.dispose?.();
        if (o.material) {
          if (Array.isArray(o.material)) o.material.forEach((m) => m.dispose?.());
          else o.material.dispose?.();
        }
      });
    }
    this.modelGroup.position.set(0, 0, 0);
    this.modelBounds = null;
  }

  clearAll() {
    this.meshLoadSeq += 1;
    this.lastMeshKey = "";
    this.clearScene();
    this.resetClipping();
    const img = document.getElementById("img-3d");
    if (img) {
      img.removeAttribute("src");
      img.style.display = "none";
    }
    this.requestRender();
  }

  enhanceMaterialWithRadiologyShader(mat, extras, isTrans) {
    const matKey = String(extras?.mat_key || "other");
    const isSSS = SSS_TISSUES.has(matKey) && !isTrans;
    const rawRim = Number(extras?.rim_strength ?? 0.14);
    const rimK = isTrans ? Math.min(rawRim * 0.45, 0.65) : Math.min(rawRim * 0.60, 0.20);
    const rimP = Number(extras?.rim_power ?? 3.2);
    const rimA = isTrans ? Math.min(Number(extras?.rim_alpha ?? 0.18) * 0.65, 0.34) : 0.0;
    const tint = Array.isArray(extras?.rim_tint) ? extras.rim_tint : [0.92, 0.96, 1.0];
    const sssK = isSSS ? 0.16 : 0.0;

    mat.envMapIntensity = 0.85 * Math.max(0.25, Math.min(1.8, this.ambient / 0.14));
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uRimColor = { value: new this.THREE.Color(tint[0], tint[1], tint[2]) };
      shader.uniforms.uRimStrength = { value: rimK };
      shader.uniforms.uRimPower = { value: rimP };
      shader.uniforms.uRimAlpha = { value: rimA };
      shader.uniforms.uSssStrength = { value: sssK };
      shader.fragmentShader =
        "uniform vec3 uRimColor;\nuniform float uRimStrength;\nuniform float uRimPower;\nuniform float uRimAlpha;\nuniform float uSssStrength;\n" +
        shader.fragmentShader;
      shader.fragmentShader = shader.fragmentShader.replace(
        "#include <emissivemap_fragment>",
        `
        #include <emissivemap_fragment>
        vec3 _fN = normalize(normal);
        if (!gl_FrontFacing) {
          _fN = -_fN;
          // Crisp darker interior shading when viewing clipped VR cross-sections
          diffuseColor.rgb *= 0.78;
        }
        vec3 _fV = normalize(vViewPosition);
        float _fNdV = clamp(abs(dot(_fN, _fV)), 0.0, 1.0);
        float _fRim = pow(1.0 - _fNdV, uRimPower);
        totalEmissiveRadiance += uRimColor * (uRimStrength * _fRim);
        if (uSssStrength > 0.001) {
          float _sssWrap = pow(1.0 - _fNdV, 1.8) * (0.35 + 0.65 * clamp(_fN.y * 0.5 + 0.5, 0.0, 1.0));
          totalEmissiveRadiance += diffuseColor.rgb * vec3(1.15, 0.42, 0.28) * (uSssStrength * _sssWrap);
        }
        diffuseColor.a = clamp(diffuseColor.a + uRimAlpha * pow(1.0 - _fNdV, 2.0), 0.0, 0.84);
        `
      );
    };
    // Key ONLY by shader-source flags (all numeric rim/SSS parameters are uniforms -> avoids 20+ ANGLE shader recompiles!)
    mat.customProgramCacheKey = () => `medseg_rad55_${isTrans ? 1 : 0}_${isSSS ? 1 : 0}`;
    mat.needsUpdate = true;
  }

  async loadWebGLScene(vis, preserveCamera = false) {
    const seq = ++this.meshLoadSeq;
    const meshKey = `superset`;
    if (meshKey === this.lastMeshKey && this.modelGroup && this.modelGroup.children.length > 0) {
      this.showWebGLMode();
      this.applyPresetAndVisibility(true);
      return true;
    }

    this.setBadge("正在构建 3D 器官网格...");
    const url = `/api/3d-mesh?preset=superset&t=${Date.now()}`;
    try {
      const resp = await fetch(url);
      if (!resp.ok) {
        if (this.modelGroup && this.modelGroup.children.length > 0) {
          this._updateTelemetryBadge();
          return true;
        }
        return false;
      }
      const buf = await resp.arrayBuffer();
      if (seq !== this.meshLoadSeq) return true;

      const loader = new this.GLTFLoader();
      const gltf = await new Promise((resolve, reject) => loader.parse(buf, "", resolve, reject));
      if (seq !== this.meshLoadSeq) return true;

      const prevPos = this.modelGroup.position.clone();
      const prevBounds = this.modelBounds ? this.modelBounds.clone() : null;
      this.clearScene();
      const root = gltf.scene;
      const hasClip = Object.values(this.clipState).some((c) => c.enabled);

      root.traverse((obj) => {
        if (!obj.isMesh) return;
        const srcMat = obj.material;
        const extras = Object.assign({}, obj.userData || {}, srcMat?.userData || {});
        const baseOp = Number(extras.op_cinematic ?? extras.base_opacity ?? srcMat?.opacity ?? 1.0);
        const effOp = Math.max(0.04, Math.min(1.0, baseOp * this.opacityScale));
        const isTrans = effOp < 0.99;
        const matKey = String(extras.mat_key || "other");
        const isSSS = SSS_TISSUES.has(matKey);
        const baseRough = srcMat.roughness ?? 0.42;
        const baseCoat = srcMat.clearcoat ?? (isSSS ? 0.34 : 0.14);

        const phys = new this.THREE.MeshPhysicalMaterial({
          color: srcMat.color ? srcMat.color.clone() : new this.THREE.Color(0xcccccc),
          metalness: srcMat.metalness ?? 0.0,
          roughness: baseRough,
          clearcoat: baseCoat,
          clearcoatRoughness: srcMat.clearcoatRoughness ?? (isSSS ? 0.20 : 0.30),
          sheen: isSSS && !isTrans ? 0.28 : 0.0,
          sheenRoughness: 0.65,
          sheenColor: isSSS ? new this.THREE.Color(0xffb4a2) : new this.THREE.Color(0x000000),
          emissive: srcMat.emissive ? srcMat.emissive.clone() : new this.THREE.Color(0x000000),
          emissiveIntensity: 0.35,
          transparent: isTrans,
          opacity: effOp,
          depthWrite: !isTrans,
          side: (isTrans || hasClip) ? this.THREE.DoubleSide : this.THREE.FrontSide,
        });
        this.enhanceMaterialWithRadiologyShader(phys, extras, isTrans);
        obj.material = phys;
        const rawLid = extras.label_id;
        obj.userData.labelId = rawLid !== undefined && rawLid !== null && Number.isFinite(Number(rawLid)) ? Number(rawLid) : null;
        obj.userData.memberIds = Array.isArray(extras.member_ids) ? extras.member_ids.map(Number) : null;
        obj.userData.isLungShell = Boolean(extras.is_lung_shell);
        obj.userData.singleBrainOnly = Boolean(extras.single_brain_only);
        obj.userData.tier = String(extras.tier || "organ");
        obj.userData.baseOpacity = baseOp;
        obj.userData.baseRoughness = baseRough;
        obj.userData.baseClearcoat = baseCoat;
        obj.userData.opPresets = {
          cinematic: extras.op_cinematic !== undefined ? Number(extras.op_cinematic) : baseOp,
          solid:     extras.op_solid     !== undefined ? Number(extras.op_solid)     : 1.0,
          shell:     extras.op_shell     !== undefined ? Number(extras.op_shell)     : (isTrans ? baseOp : 0.30),
          vascular:  extras.op_vascular  !== undefined ? Number(extras.op_vascular)  : 1.0,
          wireframe: extras.op_wireframe !== undefined ? Number(extras.op_wireframe) : 1.0,
        };
        obj.userData.matKey = matKey;
        const geo = obj.geometry;
        obj.userData.vertCount = geo?.attributes?.position?.count || 0;
        obj.userData.triCount = geo?.index ? Math.floor(geo.index.count / 3) : Math.floor((geo?.attributes?.position?.count || 0) / 3);
        obj.castShadow = !isTrans && effOp > 0.65;
        obj.receiveShadow = true;
        obj.renderOrder = isTrans ? (matKey === "context_brain" ? 3 : 2) : 0;
      });

      this.modelGroup.add(root);
      this.lastMeshKey = meshKey;
      if (preserveCamera && prevBounds) {
        this.modelGroup.position.copy(prevPos);
        this.modelBounds = prevBounds;
        this._updateClippingPlanes();
      } else {
        this.fitCameraToGroup();
      }
      this.showWebGLMode();
      this.applyColorsToScene();
      this.applyPresetAndVisibility(true);
      return true;
    } catch (err) {
      console.warn("GLB load failed, keeping existing scene or falling back to VTK PNG:", err);
      if (this.modelGroup && this.modelGroup.children.length > 0) {
        this._updateTelemetryBadge();
        return true;
      }
      return false;
    }
  }

  refreshPng(isDrag = false) {
    const img = document.getElementById("img-3d");
    if (!img) return;
    this.showFallbackMode();
    const vis = encodeURIComponent(this.visibleQuery());
    img.src = `/api/3d-preview?az=${this.az.toFixed(1)}&el=${this.el.toFixed(1)}&mode=${this.mode}&preset=${this.preset}&material=${this.material}&ambient=${this.ambient.toFixed(2)}&opacity=${this.opacityScale.toFixed(2)}&engine=${this.engine}&drag=${isDrag ? 1 : 0}&visible=${vis}&t=${Date.now()}`;
  }

  async refresh(isDrag = false, forceReload = false) {
    if (forceReload) {
      this.lastMeshKey = "";
    }
    if (this.mode === "mip") {
      this.refreshPng(isDrag);
      return;
    }
    if (!isDrag) {
      const ok = await this.ensureWebGL();
      if (ok) {
        // Load full scene on new case/preset so subsequent organ show/hide is 0ms instant!
        const vis = forceReload ? "" : this.visibleQuery();
        const loaded = await this.loadWebGLScene(vis, false);
        if (loaded) return;
      }
    } else if (this.webglReady) {
      return;
    }
    this.refreshPng(isDrag);
  }

  scheduleDragAndSettle() {
    if (this.webglReady && this.mode !== "mip") return;
    clearTimeout(this.dragTimer);
    clearTimeout(this.settleTimer);
    this.dragTimer = setTimeout(() => this.refreshPng(true), 60);
    this.settleTimer = setTimeout(() => this.refreshPng(false), 180);
  }

  bindEvents() {
    const stage = document.getElementById("stage-3d");
    if (!stage) return;
    stage.addEventListener("contextmenu", (e) => e.preventDefault());
    this.magnifierOverlay = new ROIMagnifierOverlay(stage, () => {
      const c = document.getElementById("canvas-3d");
      if (c && c.style.display !== "none" && c.width > 0) return c;
      return document.getElementById("img-3d");
    });

    stage.addEventListener("mousedown", (e) => {
      if (this.magnifierMode && e.button === 0) {
        e.preventDefault();
        e.stopPropagation();
        this._magDrawing = true;
        this.magnifierOverlay?.startDraw(e.clientX, e.clientY);
        return;
      }
      if (this.webglReady && this.mode !== "mip") return;
      this.dragging = { x: e.clientX, y: e.clientY };
      stage.style.cursor = "grabbing";
    }, true);
    window.addEventListener("mousemove", (e) => {
      if (this._magDrawing) {
        this.magnifierOverlay?.updateDraw(e.clientX, e.clientY);
        return;
      }
      if (!this.dragging) return;
      const dx = e.clientX - this.dragging.x;
      const dy = e.clientY - this.dragging.y;
      this.dragging = { x: e.clientX, y: e.clientY };
      this.az = (this.az + dx * 0.9) % 360;
      this.el = Math.max(-85, Math.min(85, this.el + dy * 0.7));
      this.scheduleDragAndSettle();
    });
    window.addEventListener("mouseup", (e) => {
      if (this._magDrawing) {
        this._magDrawing = false;
        this.magnifierOverlay?.finishDraw(e.clientX, e.clientY);
        return;
      }
      if (!this.dragging) return;
      this.dragging = null;
      stage.style.cursor = "grab";
      clearTimeout(this.settleTimer);
      this.settleTimer = setTimeout(() => this.refreshPng(false), 150);
    });

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.setPreset(btn.dataset.preset);
      });
    });

    const mipBtn = document.getElementById("btn-3d-mip");
    if (mipBtn) {
      mipBtn.addEventListener("click", () => {
        this.mode = this.mode === "mip" ? "surface" : "mip";
        if (this.mode === "mip") this.stopCine();
        mipBtn.classList.toggle("active", this.mode === "mip");
        this.refresh(false);
      });
    }

    // 3D Cinematic Plane Cine-Sweep Quick Button in Viewport Header
    const cineTopBtn = document.getElementById("btn-3d-cine");
    const clipPanel = document.getElementById("clip-3d-panel");
    if (cineTopBtn) {
      cineTopBtn.addEventListener("click", () => {
        if (clipPanel && (clipPanel.style.display === "none" || !clipPanel.style.display)) {
          clipPanel.style.display = "flex";
        }
        this.toggleCine(this.cine.axis);
      });
    }

    // VR 3D Cross-Section Slicing Controls
    const clipBtn = document.getElementById("btn-3d-clip");
    if (clipBtn && clipPanel) {
      clipBtn.addEventListener("click", () => {
        const open = clipPanel.style.display === "none" || !clipPanel.style.display;
        clipPanel.style.display = open ? "flex" : "none";
        // Auto-enable Axial cut plane on first open if none active so user immediately sees internal anatomy!
        if (open && !Object.values(this.clipState).some((c) => c.enabled)) {
          this.clipState.axial.enabled = true;
          const chkAx = document.getElementById("chk-clip-axial");
          if (chkAx) chkAx.checked = true;
          this._updateClippingPlanes();
        }
      });
    }
    for (const axis of ["axial", "coronal", "sagittal"]) {
      const chk = document.getElementById(`chk-clip-${axis}`);
      const sld = document.getElementById(`sld-clip-${axis}`);
      const lbl = document.getElementById(`val-clip-${axis}`);
      const flp = document.getElementById(`btn-clip-flip-${axis}`);
      const rowPlay = document.getElementById(`btn-cine-${axis}`);
      if (chk) {
        chk.addEventListener("change", () => {
          this.clipState[axis].enabled = Boolean(chk.checked);
          if (!chk.checked && this.cine.playing && this.cine.axis === axis) {
            this.stopCine();
          }
          this._updateClippingPlanes();
        });
      }
      if (sld) {
        sld.addEventListener("input", () => {
          if (this.cine.playing && this.cine.axis === axis) {
            this.stopCine();
          }
          const v = Number(sld.value);
          this.clipState[axis].frac = Math.max(0, Math.min(1, v / 100));
          if (!this.clipState[axis].enabled) {
            this.clipState[axis].enabled = true;
            if (chk) chk.checked = true;
          }
          if (lbl) lbl.textContent = `${v}%`;
          this._updateClippingPlanes();
          if (this.clipLink2D && this.onClipSync2D) {
            this.onClipSync2D(axis, this.clipState[axis].frac);
          }
        });
      }
      if (flp) {
        flp.addEventListener("click", () => {
          this.clipState[axis].flip = !this.clipState[axis].flip;
          flp.classList.toggle("active", this.clipState[axis].flip);
          if (!this.clipState[axis].enabled) {
            this.clipState[axis].enabled = true;
            if (chk) chk.checked = true;
          }
          this._updateClippingPlanes();
        });
      }
      if (rowPlay) {
        rowPlay.addEventListener("click", () => this.toggleCine(axis));
      }
    }
    document.querySelectorAll("[data-cine-axis]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ax = btn.dataset.cineAxis;
        if (this.cine.playing) {
          this.setCineAxis(ax, true);
        } else {
          this.setCineAxis(ax, false);
          this.startCine(ax, { resetToStart: true, alignCamera: true });
        }
      });
    });
    document.querySelectorAll("[data-cine-speed]").forEach((btn) => {
      btn.addEventListener("click", () => this.setCineSpeed(Number(btn.dataset.cineSpeed)));
    });
    const mainCineBtn = document.getElementById("btn-cine-toggle");
    if (mainCineBtn) {
      mainCineBtn.addEventListener("click", () => this.toggleCine(this.cine.axis));
    }
    const loopChk = document.getElementById("chk-cine-loop");
    if (loopChk) {
      loopChk.addEventListener("change", () => {
        this.cine.loop = Boolean(loopChk.checked);
      });
    }
    const linkChk = document.getElementById("chk-clip-link-2d");
    if (linkChk) {
      linkChk.addEventListener("change", () => {
        this.clipLink2D = Boolean(linkChk.checked);
      });
    }
    const rstBtn = document.getElementById("btn-clip-reset");
    if (rstBtn) {
      rstBtn.addEventListener("click", () => this.resetClipping());
    }
    const closeClipBtn = document.getElementById("btn-clip-close");
    if (closeClipBtn && clipPanel) {
      closeClipBtn.addEventListener("click", () => {
        clipPanel.style.display = "none";
      });
    }

    document.querySelectorAll("[data-cam]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [a, e] = btn.dataset.cam.split(",").map(Number);
        this.setCameraAngles(a, e);
        if (!this.webglReady || this.mode === "mip") this.refreshPng(false);
      });
    });

    const ambSld = document.getElementById("sld-ambient");
    if (ambSld) {
      ambSld.addEventListener("input", () => {
        this.ambient = Number(ambSld.value) / 100;
        if (this.webglReady && this.mode !== "mip") this.applyAmbientIntensity();
        else this.scheduleDragAndSettle();
      });
    }

    const opSld = document.getElementById("sld-3d-opacity");
    if (opSld) {
      opSld.addEventListener("input", () => {
        this.setOpacityScale(Number(opSld.value) / 100);
      });
    }
  }
}
