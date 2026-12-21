// 3D MedSeg Hub — Taste-Skill Inspired Docs Interaction & Desktop-Parity 5-Mode WebGL2 PBR Viewer
import * as THREE from "three";
import { OrbitControls } from "../vendor/three/OrbitControls.js";
import { GLTFLoader } from "../vendor/three/GLTFLoader.js";

const PALETTES = {
  radiology:     ["#C8553D", "#FFB21C", "#38D4E8", "#52B788", "#2CA6A4", "#3D85C6", "#8E63CE", "#C95D8E", "#E0242B", "#E8873A"],
  nature_npg:    ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2", "#DC0000", "#7E6148", "#B09C85"],
  okabe_ito:     ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#8E63CE", "#2CA6A4", "#B84A39"],
  tol_muted:     ["#CC6677", "#332288", "#DDCC77", "#117733", "#88CCEE", "#882255", "#44AA99", "#999933", "#AA4499", "#6699CC"],
  high_contrast: ["#FF3B30", "#007AFF", "#34C759", "#FFCC00", "#AF52DE", "#00C7BE", "#FF9500", "#FF2D55", "#5856D6", "#30B0C7"],
};

const SCENES = {
  kits23: {
    url: "assets/models/kits23_renal.glb",
    title: "KiTS23 CT · 肾实质 / 肾肿瘤 / 肾囊肿",
    legend: [
      { id: 1, name: "肾实质 (Kidney)" },
      { id: 2, name: "肾肿瘤 (Tumor)" },
      { id: 3, name: "肾囊肿 (Cyst)" },
    ],
  },
  liver: {
    url: "assets/models/liver_segments.glb",
    title: "Couinaud 肝八段 CT · S1–S8 分区",
    legend: [
      { id: 1, name: "肝段 S1" }, { id: 2, name: "肝段 S2" },
      { id: 3, name: "肝段 S3" }, { id: 4, name: "肝段 S4" },
      { id: 5, name: "肝段 S5" }, { id: 6, name: "肝段 S6" },
      { id: 7, name: "肝段 S7" }, { id: 8, name: "肝段 S8" },
    ],
  },
  brats: {
    url: "assets/models/brats_glioma.glb",
    title: "BraTS 多序列 MRI · 胶质瘤三子区",
    legend: [
      { id: 1, name: "坏死核心" },
      { id: 2, name: "瘤周水肿" },
      { id: 3, name: "增强肿瘤" },
    ],
  },
};

const PRESET_LABELS = {
  cinematic: "电影级 PBR",
  solid: "实体手术",
  shell: "透壳解剖",
  vascular: "血管骨骼",
  wireframe: "三维线框",
};

function colorForId(id, palId) {
  const arr = PALETTES[palId] || PALETTES.radiology;
  return arr[Math.abs((Number(id) || 1) - 1) % arr.length];
}

function esc(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function fmtNum(n) {
  if (n >= 1000000) return `${(n / 1000000).toFixed(2)}M`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(n);
}

/* 1. Top reading-progress hairline */
function initReadBeam() {
  const beam = document.getElementById("read-beam");
  if (!beam) return;
  const update = () => {
    const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    const pct = Math.min(100, Math.max(0, (window.scrollY / maxScroll) * 100));
    beam.style.width = `${pct.toFixed(2)}%`;
  };
  window.addEventListener("scroll", update, { passive: true });
  window.addEventListener("resize", update, { passive: true });
  update();
}

/* 2. Dual-surface Theme Toggle (Default: Light Porcelain + Darkroom / Toggle: Dark Studio) */
function initThemeToggle() {
  const btn = document.getElementById("btn-theme-toggle");
  const lbl = document.getElementById("theme-toggle-lbl");
  const root = document.documentElement;
  const apply = (mode) => {
    if (mode === "studio") {
      root.setAttribute("data-theme", "studio");
      if (lbl) lbl.textContent = "明室纸白";
    } else {
      root.removeAttribute("data-theme");
      if (lbl) lbl.textContent = "深色暗室";
    }
    try { localStorage.setItem("medseg_docs_theme", mode); } catch (_) {}
  };
  let saved = "porcelain";
  try { saved = localStorage.getItem("medseg_docs_theme") || "porcelain"; } catch (_) {}
  apply(saved === "studio" ? "studio" : "porcelain");
  btn?.addEventListener("click", () => {
    const isStudio = root.getAttribute("data-theme") === "studio";
    apply(isStudio ? "porcelain" : "studio");
  });
}

/* 3. Desktop-Parity 5-Mode WebGL2 PBR Viewer + Independent X/Y/Z Live Dissection */
function initHero3D() {
  const stage = document.getElementById("hero-3d-stage");
  const canvas = document.getElementById("hero-3d-canvas");
  const statusEl = document.getElementById("hero-3d-status");
  const telemetryEl = document.getElementById("hero-3d-telemetry");
  const legendEl = document.getElementById("hero-3d-legend");
  if (!stage || !canvas) return;

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true, powerPreference: "high-performance" });
  } catch (err) {
    if (statusEl) statusEl.textContent = "当前环境未启用 WebGL2，请查看下方实测展陈";
    return;
  }

  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.localClippingEnabled = true;

  const scene = new THREE.Scene();

  // Studio softbox environment (matching desktop viewer3d.js)
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x0c141d);
  [
    { pos: [-6, 7, 7], rot: [0.55, -0.6, 0], size: [6, 5], color: 0xfff1db, p: 2.3 },
    { pos: [7, 3, 6], rot: [0.25, 0.75, 0], size: [6, 5], color: 0xdceaff, p: 0.95 },
    { pos: [4, 5, -8], rot: [-0.4, 2.65, 0], size: [5, 4], color: 0x82c5b7, p: 1.55 },
    { pos: [0, 9, 0], rot: [Math.PI / 2, 0, 0], size: [7, 7], color: 0xffffff, p: 0.65 },
  ].forEach((s) => {
    const m = new THREE.Mesh(
      new THREE.PlaneGeometry(s.size[0], s.size[1]),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(s.color).multiplyScalar(s.p), side: THREE.DoubleSide }),
    );
    m.position.set(...s.pos);
    m.rotation.set(...s.rot);
    envScene.add(m);
  });
  scene.environment = pmrem.fromScene(envScene, 0.04).texture;
  envScene.traverse((o) => { o.geometry?.dispose?.(); o.material?.dispose?.(); });
  pmrem.dispose();

  scene.add(new THREE.HemisphereLight(0xf6efe6, 0x16222c, 0.48));
  const key = new THREE.DirectionalLight(0xfff1db, 1.80);
  key.position.set(-4.5, 5.5, 5.2);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0x9ed8cf, 1.10);
  rim.position.set(4.5, 3.6, -5.2);
  scene.add(rim);
  const fill = new THREE.DirectionalLight(0xdceaff, 0.55);
  fill.position.set(5.0, 1.5, 4.0);
  scene.add(fill);

  const camera = new THREE.PerspectiveCamera(28, 1.33, 0.05, 60);
  camera.position.set(0.75, 0.45, 3.0);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.enablePan = false;
  controls.minDistance = 1.25;
  controls.maxDistance = 7.0;
  controls.autoRotate = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  controls.autoRotateSpeed = 1.15;

  const modelGroup = new THREE.Group();
  scene.add(modelGroup);

  // Independent X / Y / Z hardware clipping planes + calibrated indicator rings
  const clipPlanes = {
    y: new THREE.Plane(new THREE.Vector3(0, -1, 0), 10),
    z: new THREE.Plane(new THREE.Vector3(0, 0, -1), 10),
    x: new THREE.Plane(new THREE.Vector3(-1, 0, 0), 10),
  };
  const clipRings = {};
  const ringColors = { y: 0x82c5b7, z: 0xa78bfa, x: 0xf0b265 };
  for (const ax of ["y", "z", "x"]) {
    const ring = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.PlaneGeometry(1, 1)),
      new THREE.LineBasicMaterial({ color: ringColors[ax], transparent: true, opacity: 0.72 }),
    );
    if (ax === "y") ring.rotation.x = -Math.PI / 2;
    else if (ax === "x") ring.rotation.y = Math.PI / 2;
    ring.visible = false;
    scene.add(ring);
    clipRings[ax] = ring;
  }

  let curSceneKey = "kits23";
  let curPreset = "cinematic";
  let curPalette = "radiology";
  let isolatedId = null;
  let modelBounds = new THREE.Box3(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1));
  const clipFrac = { y: 1.0, z: 1.0, x: 1.0 };
  let isVisibleOnScreen = true;

  const loader = new GLTFLoader();
  const gltfCache = new Map();

  function syncSize() {
    const rect = stage.getBoundingClientRect();
    const w = Math.max(260, Math.round(rect.width));
    const h = Math.max(260, Math.round(rect.height));
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  syncSize();
  window.addEventListener("resize", syncSize);

  function renderNow() {
    controls.update();
    renderer.render(scene, camera);
  }

  if (typeof IntersectionObserver !== "undefined") {
    new IntersectionObserver((entries) => {
      const nowVis = entries.some((e) => e.isIntersecting);
      isVisibleOnScreen = nowVis;
      if (nowVis) renderNow();
    }, { threshold: 0.01 }).observe(stage);
  }

  function updateClipping() {
    const b = modelBounds;
    const size = new THREE.Vector3();
    const cen = new THREE.Vector3();
    b.getSize(size);
    b.getCenter(cen);
    const active = [];

    const specs = [
      { ax: "y", min: b.min.y, max: b.max.y, sx: size.x * 1.15, sy: size.z * 1.15 },
      { ax: "z", min: b.min.z, max: b.max.z, sx: size.x * 1.15, sy: size.y * 1.15 },
      { ax: "x", min: b.min.x, max: b.max.x, sx: size.z * 1.15, sy: size.y * 1.15 },
    ];
    for (const sp of specs) {
      const f = clipFrac[sp.ax];
      const ring = clipRings[sp.ax];
      if (f < 0.995) {
        const pos = sp.min + f * (sp.max - sp.min);
        clipPlanes[sp.ax].constant = pos;
        active.push(clipPlanes[sp.ax]);
        ring.visible = true;
        ring.scale.set(sp.sx, sp.sy, 1);
        if (sp.ax === "y") ring.position.set(cen.x, pos, cen.z);
        else if (sp.ax === "z") ring.position.set(cen.x, cen.y, pos);
        else ring.position.set(pos, cen.y, cen.z);
      } else {
        ring.visible = false;
      }
    }

    const planes = active.length ? active : null;
    modelGroup.traverse((o) => {
      if (!o.isMesh || !o.material) return;
      o.material.clippingPlanes = planes;
      o.material.side = active.length || o.material.transparent || o.material.wireframe ? THREE.DoubleSide : THREE.FrontSide;
      o.material.needsUpdate = true;
    });
    renderNow();
  }

  function applyLook() {
    const isWire = curPreset === "wireframe";
    const anyClip = clipFrac.x < 0.995 || clipFrac.y < 0.995 || clipFrac.z < 0.995;
    let visStructs = 0;
    let visVerts = 0;
    let visTris = 0;

    modelGroup.traverse((o) => {
      if (!o.isMesh || !o.material) return;
      const lid = o.userData.labelId || 1;
      const opMap = o.userData.opPresets || {};
      const hex = colorForId(lid, curPalette);
      o.material.color.set(hex);

      let op = opMap[curPreset];
      if (op === undefined || op === null) {
        if (curPreset === "solid" || curPreset === "wireframe") op = 1.0;
        else if (curPreset === "shell") op = lid === 1 ? 0.28 : 0.92;
        else if (curPreset === "vascular") op = lid === 1 ? 0.16 : 1.0;
        else op = Number(o.userData.baseOpacity ?? 0.96);
      }
      if (curPreset === "vascular" && op <= 0.005) {
        // On small focal specimens (kidney/liver/brain), keep primary context subtle instead of empty viewport
        op = 0.14;
      }

      if (isolatedId !== null) {
        op = lid === isolatedId ? 1.0 : 0.12;
      }

      o.visible = op > 0.005;
      if (!o.visible) return;

      const effOp = isWire ? 0.90 : Math.max(0.08, Math.min(1.0, op));
      const trans = !isWire && effOp < 0.98;
      o.material.wireframe = isWire;
      o.material.transparent = trans;
      o.material.depthWrite = !trans;
      o.material.opacity = effOp;
      o.material.roughness = isWire ? 0.65 : (curPreset === "solid" ? 0.44 : 0.30);
      o.material.clearcoat = isWire ? 0.0 : (curPreset === "solid" ? 0.16 : 0.44);
      o.material.side = (trans || anyClip || isWire) ? THREE.DoubleSide : THREE.FrontSide;
      o.material.needsUpdate = true;

      visStructs += 1;
      visVerts += Number(o.userData.vertCount || 0);
      visTris += Number(o.userData.triCount || 0);
    });

    if (telemetryEl) {
      telemetryEl.textContent = `${PRESET_LABELS[curPreset] || "PBR"} · ${visStructs} 结构 · ${fmtNum(visVerts)} 顶点 · ${fmtNum(visTris)} 三角面`;
    }
    if (legendEl) {
      legendEl.querySelectorAll(".legend-chip").forEach((chip) => {
        const lid = Number(chip.dataset.lid);
        const dot = chip.querySelector(".legend-dot");
        if (dot) dot.style.background = colorForId(lid, curPalette);
        chip.classList.toggle("is-isolated", isolatedId === lid);
      });
    }
    renderNow();
  }

  function renderLegend(meta) {
    if (!legendEl) return;
    legendEl.innerHTML = meta.legend
      .map((item) => `<button type="button" class="legend-chip" data-lid="${item.id}"><span class="legend-dot" style="background:${colorForId(item.id, curPalette)}"></span>${esc(item.name)}</button>`)
      .join("");
    legendEl.querySelectorAll(".legend-chip").forEach((chip) => {
      const lid = Number(chip.dataset.lid);
      chip.addEventListener("mouseenter", () => { isolatedId = lid; applyLook(); });
      chip.addEventListener("mouseleave", () => { isolatedId = null; applyLook(); });
      chip.addEventListener("click", () => {
        isolatedId = isolatedId === lid ? null : lid;
        applyLook();
      });
    });
  }

  function clearModel() {
    while (modelGroup.children.length) {
      const ch = modelGroup.children.pop();
      ch.traverse?.((o) => {
        if (o.isMesh) {
          o.geometry?.dispose?.();
          o.material?.dispose?.();
        }
      });
    }
  }

  async function loadScene(key) {
    const meta = SCENES[key] || SCENES.kits23;
    curSceneKey = key;
    isolatedId = null;
    if (statusEl) statusEl.textContent = `正在载入 ${meta.title}...`;
    renderLegend(meta);

    try {
      let buf = gltfCache.get(meta.url);
      if (!buf) {
        const resp = await fetch(meta.url);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        buf = await resp.arrayBuffer();
        gltfCache.set(meta.url, buf);
      }
      const gltf = await new Promise((res, rej) => loader.parse(buf.slice(0), "", res, rej));
      clearModel();

      const root = gltf.scene;
      let idx = 0;
      root.traverse((o) => {
        if (!o.isMesh) return;
        idx += 1;
        const ex = Object.assign({}, o.userData || {}, o.material?.userData || {});
        const lid = Number(ex.label_id ?? idx);
        const baseOp = Number(ex.op_cinematic ?? ex.base_opacity ?? 0.96);
        const mat = new THREE.MeshPhysicalMaterial({
          color: new THREE.Color(colorForId(lid, curPalette)),
          roughness: 0.30,
          metalness: 0.02,
          clearcoat: 0.44,
          clearcoatRoughness: 0.20,
          side: THREE.DoubleSide,
        });
        o.material = mat;
        o.userData.labelId = lid;
        o.userData.baseOpacity = baseOp;
        o.userData.opPresets = {
          cinematic: ex.op_cinematic !== undefined ? Number(ex.op_cinematic) : baseOp,
          solid:     ex.op_solid     !== undefined ? Number(ex.op_solid)     : 1.0,
          shell:     ex.op_shell     !== undefined ? Number(ex.op_shell)     : (lid === 1 ? 0.28 : 0.92),
          vascular:  ex.op_vascular  !== undefined ? Number(ex.op_vascular)  : (lid === 1 ? 0.16 : 1.0),
          wireframe: ex.op_wireframe !== undefined ? Number(ex.op_wireframe) : 1.0,
        };
        const geo = o.geometry;
        o.userData.vertCount = geo?.attributes?.position?.count || 0;
        o.userData.triCount = geo?.index ? Math.floor(geo.index.count / 3) : Math.floor((geo?.attributes?.position?.count || 0) / 3);
      });

      modelGroup.add(root);
      const box = new THREE.Box3().setFromObject(modelGroup);
      const cen = new THREE.Vector3();
      const sphere = new THREE.Sphere();
      box.getCenter(cen);
      box.getBoundingSphere(sphere);
      modelGroup.position.sub(cen);
      modelBounds = new THREE.Box3().setFromObject(modelGroup);
      const rad = Math.max(sphere.radius, 0.35);
      camera.position.set(rad * 1.10, rad * 0.50, rad * 2.55);
      controls.target.set(0, 0, 0);
      controls.update();

      applyLook();
      updateClipping();
      if (statusEl) statusEl.textContent = meta.title;
    } catch (err) {
      if (statusEl) statusEl.textContent = `模型加载失败 (${err.message})`;
    }
  }

  // Bind controls
  document.querySelectorAll("[data-hero-scene]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-hero-scene]").forEach((b) => b.classList.toggle("active", b === btn));
      loadScene(btn.dataset.heroScene);
    });
  });

  document.querySelectorAll("[data-hero-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      curPreset = btn.dataset.heroPreset;
      document.querySelectorAll("[data-hero-preset]").forEach((b) => b.classList.toggle("active", b === btn));
      applyLook();
    });
  });

  for (const ax of ["y", "z", "x"]) {
    const sld = document.getElementById(`clip-${ax}`);
    const out = document.getElementById(`clip-${ax}-val`);
    sld?.addEventListener("input", () => {
      const pct = Number(sld.value);
      clipFrac[ax] = pct / 100;
      if (out) out.textContent = pct >= 100 ? "完整" : `${pct}%`;
      updateClipping();
    });
  }

  document.getElementById("hero-palette-sel")?.addEventListener("change", (e) => {
    curPalette = e.target.value || "radiology";
    applyLook();
  });

  document.querySelectorAll("[data-hero-bg]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const hex = btn.dataset.heroBg || "#0d151c";
      document.querySelectorAll("[data-hero-bg]").forEach((b) => b.classList.toggle("active", b === btn));
      stage.style.background = hex === "#0d151c"
        ? "radial-gradient(ellipse at 50% 45%, #1c2c38 0%, #0a1016 74%)"
        : hex;
    });
  });

  const spinBtn = document.getElementById("btn-hero-spin");
  if (spinBtn) spinBtn.classList.toggle("active", controls.autoRotate);
  spinBtn?.addEventListener("click", () => {
    controls.autoRotate = !controls.autoRotate;
    spinBtn.classList.toggle("active", controls.autoRotate);
  });

  document.getElementById("btn-hero-reset")?.addEventListener("click", () => {
    isolatedId = null;
    for (const ax of ["y", "z", "x"]) {
      clipFrac[ax] = 1.0;
      const sld = document.getElementById(`clip-${ax}`);
      const out = document.getElementById(`clip-${ax}-val`);
      if (sld) sld.value = "100";
      if (out) out.textContent = "完整";
    }
    updateClipping();
    applyLook();
    loadScene(curSceneKey);
  });

  function animate() {
    requestAnimationFrame(animate);
    if (!isVisibleOnScreen) return;
    controls.update();
    renderer.render(scene, camera);
  }
  animate();
  loadScene("kits23");
}

/* 4. Specimen Filter & Full-Screen Lightbox */
function initShowcaseAndLightbox() {
  const cards = Array.from(document.querySelectorAll("#showcase-grid .specimen-card"));
  document.querySelectorAll("[data-gal-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cat = btn.dataset.galFilter;
      document.querySelectorAll("[data-gal-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      cards.forEach((c) => {
        const cats = (c.dataset.cat || "").split(/\s+/);
        c.style.display = (cat === "all" || cats.includes(cat)) ? "" : "none";
      });
    });
  });

  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-caption");
  const closeLb = () => lb?.classList.remove("open");

  cards.forEach((c) => {
    c.addEventListener("click", () => {
      const img = c.querySelector("img");
      if (!img || !lb || !lbImg) return;
      lbImg.src = img.src;
      lbImg.alt = img.alt;
      if (lbCap) lbCap.textContent = c.dataset.caption || img.alt;
      lb.classList.add("open");
    });
  });
  document.getElementById("lightbox-close")?.addEventListener("click", closeLb);
  lb?.addEventListener("click", (e) => { if (e.target === lb) closeLb(); });
  window.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLb(); });
}

/* 5. Load Live Release Metadata & 75+ Model Directory */
async function initData() {
  try {
    const meta = await fetch("data/release_meta.json").then((r) => r.json());
    const shaEl = document.getElementById("hero-sha256");
    if (shaEl && meta.installer_sha256) shaEl.textContent = meta.installer_sha256;
    const szEl = document.getElementById("hero-size-mb");
    if (szEl && meta.installer_size_mb) szEl.textContent = String(meta.installer_size_mb);
    if (meta.installer_url) {
      ["nav-dl-btn", "hero-dl-btn"].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.href = meta.installer_url;
      });
    }
    const copyBtn = document.getElementById("btn-copy-sha");
    copyBtn?.addEventListener("click", async () => {
      const cmd = `Get-FileHash .\\${meta.installer_name || "3D-MedSeg-Hub-Setup-v3.0.0-Win64.exe"} -Algorithm SHA256`;
      try {
        await navigator.clipboard.writeText(cmd);
        copyBtn.textContent = "已复制";
        setTimeout(() => { copyBtn.textContent = "复制命令"; }, 1800);
      } catch (_) {}
    });
  } catch (_) {}

  const tbody = document.getElementById("model-table-body");
  const countLbl = document.getElementById("model-count-lbl");
  const statModels = document.getElementById("stat-models");
  const searchInp = document.getElementById("model-search");
  if (!tbody) return;

  let allModels = [];
  let activeMod = "all";

  function renderTable() {
    const q = (searchInp?.value || "").trim().toLowerCase();
    const list = allModels.filter((m) => {
      const mod = String(m.modality || "CT").toUpperCase();
      if (activeMod === "hosted") {
        if (!m.hosted_release && !m.has_backup_mirror) return false;
      } else if (activeMod !== "all") {
        if (activeMod === "MRI" ? !(mod.includes("MR")) : !mod.includes(activeMod)) return false;
      }
      if (!q) return true;
      const hay = `${m.id} ${m.name} ${m.subproject} ${m.training_data} ${m.metrics} ${m.license} ${(m.clinical_tags || []).join(" ")}`.toLowerCase();
      return hay.includes(q);
    });

    if (countLbl) countLbl.textContent = `显示 ${list.length} / ${allModels.length} 项公开模型`;
    if (!list.length) {
      tbody.innerHTML = `<tr><td colspan="6">未找到匹配的公开模型，请尝试其他关键词。</td></tr>`;
      return;
    }

    tbody.innerHTML = list.map((m) => {
      const links = [];
      if (m.hosted_release && m.download_url) {
        links.push(`<a class="m-link" href="${esc(m.download_url)}" target="_blank" rel="noopener">Releases 主源下载</a>`);
      } else if (m.upstream_url || m.download_url) {
        links.push(`<a class="m-link is-muted" href="${esc(m.upstream_url || m.download_url)}" target="_blank" rel="noopener">官方上游主源</a>`);
      } else {
        links.push(`<span class="m-link is-muted">软件内自动拉取</span>`);
      }
      if (m.has_backup_mirror && m.backup_download_url) {
        const sz = m.backup_size_mb ? ` (${m.backup_size_mb} MB)` : "";
        links.push(`<a class="m-link" href="${esc(m.backup_download_url)}" target="_blank" rel="noopener">备份镜像${esc(sz)}</a>`);
      }

      return `<tr>
        <td>
          <div class="m-name">${esc(m.name)}</div>
          <div class="m-id">${esc(m.id)} · ${esc(m.subproject || m.engine)}</div>
        </td>
        <td class="m-num">${esc(m.modality || "CT")}</td>
        <td class="m-num">${esc(m.structures_count || "—")} 结构 · ≤${esc(m.vram_gb || 6)} GB</td>
        <td>
          <div>${esc(m.training_data || "公开学术数据集")}</div>
          <div class="m-metric">${esc(m.metrics || "见上游公开基准")}</div>
        </td>
        <td class="m-num">${esc(m.license || "Open")}</td>
        <td><div class="m-links">${links.join("")}</div></td>
      </tr>`;
    }).join("");
  }

  try {
    const data = await fetch("data/models.json").then((r) => r.json());
    allModels = Array.isArray(data.models) ? data.models : [];
    if (statModels && allModels.length) statModels.textContent = String(allModels.length);
    renderTable();
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6">模型目录加载失败 (${esc(err.message)})</td></tr>`;
  }

  document.querySelectorAll("[data-mod-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeMod = btn.dataset.modFilter;
      document.querySelectorAll("[data-mod-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      renderTable();
    });
  });
  searchInp?.addEventListener("input", renderTable);
}

initReadBeam();
initThemeToggle();
initHero3D();
initShowcaseAndLightbox();
initData();
