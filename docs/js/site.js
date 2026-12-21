// 3D MedSeg Hub — Living Anatomical Atlas (WebGL2 Hero, Parallax, Curtain, Kinetic Mosaic, WebCrypto SHA-256)
import * as THREE from "three";
import { OrbitControls } from "../vendor/three/OrbitControls.js";
import { GLTFLoader } from "../vendor/three/GLTFLoader.js";

const REDUCED_MOTION = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches || false;

const PALETTES = {
  radiology: ["#C8553D", "#FFB21C", "#38D4E8", "#52B788", "#2CA6A4", "#3D85C6", "#8E63CE", "#C95D8E"],
};

const SCENES = {
  kits23: {
    url: "assets/models/kits23_renal.glb",
    title: "KiTS23 肾肿瘤 CT",
    legend: [
      { id: 1, name: "肾实质" },
      { id: 2, name: "肾肿瘤" },
      { id: 3, name: "肾囊肿" },
    ],
  },
  liver: {
    url: "assets/models/liver_segments.glb",
    title: "Couinaud 肝八段",
    legend: [
      { id: 1, name: "S1" }, { id: 2, name: "S2" }, { id: 3, name: "S3" }, { id: 4, name: "S4" },
      { id: 5, name: "S5" }, { id: 6, name: "S6" }, { id: 7, name: "S7" }, { id: 8, name: "S8" },
    ],
  },
  brats: {
    url: "assets/models/brats_glioma.glb",
    title: "BraTS 胶质瘤 MRI",
    legend: [
      { id: 1, name: "坏死核心" },
      { id: 2, name: "瘤周水肿" },
      { id: 3, name: "增强肿瘤" },
    ],
  },
};

const PRESET_LABELS = {
  cinematic: "电影级",
  solid: "实体",
  shell: "透壳",
  vascular: "血管骨",
  wireframe: "网格",
};

function colorForId(id) {
  const arr = PALETTES.radiology;
  return arr[Math.abs((Number(id) || 1) - 1) % arr.length];
}

function esc(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function highlightText(text, query) {
  const safe = esc(text);
  if (!query) return safe;
  const escapedQ = query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return safe.replace(new RegExp(`(${escapedQ})`, "gi"), "<mark>$1</mark>");
}

function fmtNum(n) {
  if (n >= 1000000) return `${(n / 1000000).toFixed(2)}M`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(n);
}

/* 1. Reading Beam + Staggered Editorial Entrance + Count-Up Metrics */
function initMotionChoreography() {
  const beam = document.getElementById("read-beam");
  const updateBeam = () => {
    if (!beam) return;
    const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    beam.style.width = `${Math.min(100, Math.max(0, (window.scrollY / maxS) * 100)).toFixed(2)}%`;
  };
  window.addEventListener("scroll", updateBeam, { passive: true });
  window.addEventListener("resize", updateBeam, { passive: true });
  updateBeam();

  const reveals = Array.from(document.querySelectorAll(".reveal"));
  if (REDUCED_MOTION || typeof IntersectionObserver === "undefined") {
    reveals.forEach((el) => el.classList.add("is-in"));
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      e.target.classList.add("is-in");
      e.target.querySelectorAll("[data-count-to]").forEach((numEl) => {
        if (numEl.dataset.counted) return;
        numEl.dataset.counted = "1";
        const target = parseFloat(numEl.dataset.countTo || "0");
        const suffix = numEl.dataset.suffix || "";
        const isFloat = String(numEl.dataset.countTo || "").includes(".");
        const start = performance.now();
        const dur = 900;
        const step = (now) => {
          const p = Math.min(1, (now - start) / dur);
          const eased = 1 - Math.pow(1 - p, 3);
          const v = target * eased;
          numEl.textContent = (isFloat ? v.toFixed(1) : String(Math.round(v))) + suffix;
          if (p < 1) requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      });
      io.unobserve(e.target);
    });
  }, { threshold: 0.16 });
  reveals.forEach((el) => io.observe(el));
}

/* 2. Silk Ivory / Darkroom Theme Toggle */
function initThemeToggle() {
  const btn = document.getElementById("btn-theme-toggle");
  const lbl = document.getElementById("theme-toggle-lbl");
  const root = document.documentElement;
  const apply = (mode) => {
    if (mode === "darkroom") {
      root.setAttribute("data-theme", "darkroom");
      if (lbl) lbl.textContent = "丝绸纸白";
    } else {
      root.removeAttribute("data-theme");
      if (lbl) lbl.textContent = "暗室模式";
    }
    try { localStorage.setItem("medseg_atlas_theme", mode); } catch (_) {}
  };
  let saved = "ivory";
  try { saved = localStorage.getItem("medseg_atlas_theme") || "ivory"; } catch (_) {}
  apply(saved === "darkroom" ? "darkroom" : "ivory");
  btn?.addEventListener("click", () => {
    apply(root.getAttribute("data-theme") === "darkroom" ? "ivory" : "darkroom");
  });
}

/* 3. Living Interactive WebGL2 3D Hero Stage (Parallax + 5 Modes + XYZ Dissection + Hover Isolation) */
function initLivingHero3D() {
  const stage = document.getElementById("hero-3d-stage");
  const canvas = document.getElementById("hero-3d-canvas");
  const telemetryEl = document.getElementById("hero-3d-telemetry");
  const legendEl = document.getElementById("hero-3d-legend");
  if (!stage || !canvas) return;

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
  } catch (err) {
    if (telemetryEl) telemetryEl.textContent = "WebGL2 不可用，请浏览下方图谱";
    return;
  }

  renderer.setClearColor(0x000000, 0);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.localClippingEnabled = true;

  const scene = new THREE.Scene();

  // Studio softbox IBL (Warm upper-left key + cool anatomical teal rim)
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x081716);
  [
    { pos: [-6, 7, 7], rot: [0.55, -0.6, 0], size: [6, 5], color: 0xfff0d8, p: 2.35 },
    { pos: [7, 3, 6], rot: [0.25, 0.75, 0], size: [6, 5], color: 0xd8f0ec, p: 1.05 },
    { pos: [4, 5, -8], rot: [-0.4, 2.65, 0], size: [5, 4], color: 0x57bcae, p: 1.65 },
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

  scene.add(new THREE.HemisphereLight(0xfaf4e8, 0x0b1f1c, 0.50));
  const key = new THREE.DirectionalLight(0xfff1dc, 1.85);
  key.position.set(-4.6, 5.6, 5.2);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0x74d0c3, 1.18);
  rim.position.set(4.6, 3.6, -5.0);
  scene.add(rim);
  const fill = new THREE.DirectionalLight(0xdcecf5, 0.52);
  fill.position.set(5.2, 1.4, 4.2);
  scene.add(fill);

  const camera = new THREE.PerspectiveCamera(27, 1.25, 0.05, 60);
  camera.position.set(0.75, 0.42, 3.1);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.enablePan = false;
  controls.minDistance = 1.3;
  controls.maxDistance = 6.8;
  controls.autoRotate = !REDUCED_MOTION;
  controls.autoRotateSpeed = 1.05;

  const pivotGroup = new THREE.Group();
  const modelGroup = new THREE.Group();
  pivotGroup.add(modelGroup);
  scene.add(pivotGroup);

  // Subtle pointer parallax (±3 deg with 0.08 interpolation)
  let targetRotX = 0;
  let targetRotY = 0;
  if (!REDUCED_MOTION) {
    window.addEventListener("pointermove", (e) => {
      const nx = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1;
      const ny = (e.clientY / Math.max(1, window.innerHeight)) * 2 - 1;
      targetRotY = nx * 0.052;
      targetRotX = ny * 0.036;
    }, { passive: true });
  }

  // Independent X/Y/Z clipping planes + brass/teal cut rings
  const clipPlanes = {
    y: new THREE.Plane(new THREE.Vector3(0, -1, 0), 10),
    z: new THREE.Plane(new THREE.Vector3(0, 0, -1), 10),
    x: new THREE.Plane(new THREE.Vector3(-1, 0, 0), 10),
  };
  const clipRings = {};
  const ringColors = { y: 0x74d0c3, z: 0xd4ba88, x: 0xe2786f };
  for (const ax of ["y", "z", "x"]) {
    const ring = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.PlaneGeometry(1, 1)),
      new THREE.LineBasicMaterial({ color: ringColors[ax], transparent: true, opacity: 0.72 }),
    );
    if (ax === "y") ring.rotation.x = -Math.PI / 2;
    else if (ax === "x") ring.rotation.y = Math.PI / 2;
    ring.visible = false;
    pivotGroup.add(ring);
    clipRings[ax] = ring;
  }

  let curSceneKey = "kits23";
  let curPreset = "cinematic";
  let isolatedId = null;
  let modelBounds = new THREE.Box3(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1));
  const clipFrac = { y: 1.0, z: 1.0, x: 1.0 };
  let isVisibleOnScreen = true;

  const loader = new GLTFLoader();
  const gltfCache = new Map();

  function renderNow() {
    controls.update();
    renderer.render(scene, camera);
  }

  function syncSize() {
    const rect = stage.getBoundingClientRect();
    const w = Math.max(240, Math.round(rect.width));
    const h = Math.max(240, Math.round(rect.height));
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderNow();
  }
  syncSize();
  window.addEventListener("resize", syncSize);

  if (typeof IntersectionObserver !== "undefined") {
    new IntersectionObserver((entries) => {
      const vis = entries.some((e) => e.isIntersecting);
      isVisibleOnScreen = vis;
      if (vis) renderNow();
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
      o.material.side = (active.length || o.material.transparent || o.material.wireframe) ? THREE.DoubleSide : THREE.FrontSide;
      o.material.needsUpdate = true;
    });
    renderNow();
  }

  function applyLook() {
    const isWire = curPreset === "wireframe";
    const anyClip = clipFrac.x < 0.995 || clipFrac.y < 0.995 || clipFrac.z < 0.995;
    let visStructs = 0;
    let visTris = 0;

    modelGroup.traverse((o) => {
      if (!o.isMesh || !o.material) return;
      const lid = o.userData.labelId || 1;
      const opMap = o.userData.opPresets || {};
      o.material.color.set(colorForId(lid));

      let op = opMap[curPreset];
      if (op === undefined || op === null) {
        if (curPreset === "solid" || curPreset === "wireframe") op = 1.0;
        else if (curPreset === "shell") op = lid === 1 ? 0.28 : 0.92;
        else if (curPreset === "vascular") op = lid === 1 ? 0.16 : 1.0;
        else op = Number(o.userData.baseOpacity ?? 0.96);
      }
      if (curPreset === "vascular" && op <= 0.005) op = 0.14;
      if (isolatedId !== null) op = lid === isolatedId ? 1.0 : 0.12;

      o.visible = op > 0.005;
      if (!o.visible) return;
      const effOp = isWire ? 0.90 : Math.max(0.08, Math.min(1.0, op));
      const trans = !isWire && effOp < 0.98;
      o.material.wireframe = isWire;
      o.material.transparent = trans;
      o.material.depthWrite = !trans;
      o.material.opacity = effOp;
      o.material.roughness = isWire ? 0.65 : (curPreset === "solid" ? 0.44 : 0.28);
      o.material.clearcoat = isWire ? 0.0 : (curPreset === "solid" ? 0.16 : 0.46);
      o.material.side = (trans || anyClip || isWire) ? THREE.DoubleSide : THREE.FrontSide;
      o.material.needsUpdate = true;

      visStructs += 1;
      visTris += Number(o.userData.triCount || 0);
    });

    const meta = SCENES[curSceneKey] || SCENES.kits23;
    if (telemetryEl) {
      telemetryEl.textContent = `${meta.title} · ${PRESET_LABELS[curPreset] || "PBR"} · ${visStructs} 结构 · ${fmtNum(visTris)} 三角面`;
    }
    if (legendEl) {
      legendEl.querySelectorAll(".leg-chip").forEach((c) => {
        c.classList.toggle("is-isolated", isolatedId === Number(c.dataset.lid));
      });
    }
    renderNow();
  }

  function renderLegend(meta) {
    if (!legendEl) return;
    legendEl.innerHTML = meta.legend
      .map((item) => `<button type="button" class="leg-chip" data-lid="${item.id}"><span class="leg-dot" style="background:${colorForId(item.id)}"></span>${esc(item.name)}</button>`)
      .join("");
    legendEl.querySelectorAll(".leg-chip").forEach((chip) => {
      const lid = Number(chip.dataset.lid);
      chip.addEventListener("mouseenter", () => { isolatedId = lid; applyLook(); });
      chip.addEventListener("mouseleave", () => { isolatedId = null; applyLook(); });
      chip.addEventListener("click", () => { isolatedId = isolatedId === lid ? null : lid; applyLook(); });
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
    if (telemetryEl) telemetryEl.textContent = `正在载入 ${meta.title}...`;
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
        o.material = new THREE.MeshPhysicalMaterial({
          color: new THREE.Color(colorForId(lid)),
          roughness: 0.28,
          metalness: 0.02,
          clearcoat: 0.46,
          clearcoatRoughness: 0.20,
          side: THREE.DoubleSide,
        });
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
      // Generous studio framing so both kidneys/segments remain 100% unclipped with calm emerald margin
      camera.position.set(rad * 1.12, rad * 0.48, rad * 3.45);
      controls.target.set(0, 0, 0);
      controls.update();

      applyLook();
      updateClipping();
    } catch (err) {
      if (telemetryEl) telemetryEl.textContent = `加载失败 (${err.message})`;
    }
  }

  // Bind controls
  canvas.addEventListener("dblclick", () => loadScene(curSceneKey));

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

  const clipDrawer = document.getElementById("clip-drawer");
  const clipBtn = document.getElementById("btn-toggle-clip");
  clipBtn?.addEventListener("click", () => {
    const open = !clipDrawer?.classList.contains("open");
    clipDrawer?.classList.toggle("open", open);
    clipBtn.classList.toggle("active", open);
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

  document.getElementById("btn-clip-reset")?.addEventListener("click", () => {
    for (const ax of ["y", "z", "x"]) {
      clipFrac[ax] = 1.0;
      const sld = document.getElementById(`clip-${ax}`);
      const out = document.getElementById(`clip-${ax}-val`);
      if (sld) sld.value = "100";
      if (out) out.textContent = "完整";
    }
    updateClipping();
  });

  const spinBtn = document.getElementById("btn-hero-spin");
  if (spinBtn) spinBtn.classList.toggle("active", controls.autoRotate);
  spinBtn?.addEventListener("click", () => {
    controls.autoRotate = !controls.autoRotate;
    spinBtn.classList.toggle("active", controls.autoRotate);
  });

  function animate() {
    requestAnimationFrame(animate);
    if (!isVisibleOnScreen) return;
    if (!REDUCED_MOTION) {
      pivotGroup.rotation.y += (targetRotY - pivotGroup.rotation.y) * 0.08;
      pivotGroup.rotation.x += (targetRotX - pivotGroup.rotation.x) * 0.08;
    }
    controls.update();
    renderer.render(scene, camera);
  }
  animate();
  loadScene("kits23");
}

/* 4. Interactive Draggable Before/After Curtain (Section II) */
function initSplitCurtain() {
  const stage = document.getElementById("curtain-stage");
  if (!stage) return;
  let pct = 46;
  const setPct = (v) => {
    pct = Math.max(8, Math.min(92, v));
    stage.style.setProperty("--split", `${pct.toFixed(1)}%`);
    stage.setAttribute("aria-valuenow", String(Math.round(pct)));
  };
  setPct(46);

  const updateFromClientX = (clientX) => {
    const r = stage.getBoundingClientRect();
    if (r.width <= 0) return;
    setPct(((clientX - r.left) / r.width) * 100);
  };

  let dragging = false;
  stage.addEventListener("pointerdown", (e) => {
    dragging = true;
    stage.setPointerCapture?.(e.pointerId);
    updateFromClientX(e.clientX);
  });
  stage.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    updateFromClientX(e.clientX);
  });
  const endDrag = () => { dragging = false; };
  stage.addEventListener("pointerup", endDrag);
  stage.addEventListener("pointercancel", endDrag);

  stage.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") { e.preventDefault(); setPct(pct - 4); }
    else if (e.key === "ArrowRight") { e.preventDefault(); setPct(pct + 4); }
  });
}

/* 5. Asymmetric Atlas Cursor Spotlight, Modality Filters & Lightbox (Section III) */
function initAtlasGallery() {
  const tiles = Array.from(document.querySelectorAll(".atlas-tile"));

  // Cursor spotlight via rAF
  if (!REDUCED_MOTION) {
    tiles.forEach((tile) => {
      let raf = 0;
      tile.addEventListener("pointermove", (e) => {
        if (raf) return;
        raf = requestAnimationFrame(() => {
          raf = 0;
          const r = tile.getBoundingClientRect();
          tile.style.setProperty("--mx", `${((e.clientX - r.left) / Math.max(1, r.width)) * 100}%`);
          tile.style.setProperty("--my", `${((e.clientY - r.top) / Math.max(1, r.height)) * 100}%`);
        });
      }, { passive: true });
    });
  }

  document.querySelectorAll("[data-atlas-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cat = btn.dataset.atlasFilter;
      document.querySelectorAll("[data-atlas-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      tiles.forEach((t) => {
        const cats = (t.dataset.cat || "").split(/\s+/);
        t.classList.toggle("is-hidden", !(cat === "all" || cats.includes(cat)));
      });
    });
  });

  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-caption");
  const closeLb = () => lb?.classList.remove("open");

  tiles.forEach((t) => {
    t.addEventListener("click", () => {
      const img = t.querySelector("img");
      if (!img || !lb || !lbImg) return;
      lbImg.src = img.src;
      lbImg.alt = img.alt;
      if (lbCap) lbCap.textContent = t.dataset.caption || img.alt;
      lb.classList.add("open");
    });
  });
  document.getElementById("lightbox-close")?.addEventListener("click", closeLb);
  lb?.addEventListener("click", (e) => { if (e.target === lb) closeLb(); });
  window.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLb(); });
}

/* 6. Compact 3-Tab Morphing Workflow + Browser WebCrypto Local SHA-256 Verifier (Section IV) */
function initWorkflowAndSha(expectedShaRef) {
  const tabs = Array.from(document.querySelectorAll("[data-wf-idx]"));
  const panes = Array.from(document.querySelectorAll("[data-wf-pane]"));
  const bar = document.getElementById("wf-ink-bar");

  tabs.forEach((t) => {
    t.addEventListener("click", () => {
      const idx = Number(t.dataset.wfIdx || 0);
      tabs.forEach((x) => x.classList.toggle("active", x === t));
      panes.forEach((p) => p.classList.toggle("active", Number(p.dataset.wfPane) === idx));
      if (bar) bar.style.transform = `translateX(${idx * 100}%)`;
    });
  });

  const fileInp = document.getElementById("sha-file-input");
  const verifyBtn = document.getElementById("btn-verify-local");
  const statusEl = document.getElementById("sha-verify-status");
  verifyBtn?.addEventListener("click", () => fileInp?.click());
  fileInp?.addEventListener("change", async () => {
    const f = fileInp.files?.[0];
    if (!f || !statusEl) return;
    statusEl.classList.remove("is-err");
    statusEl.textContent = "正在计算 SHA-256...";
    try {
      const buf = await f.arrayBuffer();
      const hashBuf = await crypto.subtle.digest("SHA-256", buf);
      const hex = Array.from(new Uint8Array(hashBuf)).map((b) => b.toString(16).padStart(2, "0")).join("");
      const exp = (expectedShaRef.value || "").trim().toLowerCase();
      if (exp && hex === exp) {
        statusEl.textContent = "校验通过：与官方发布完全一致";
      } else {
        statusEl.classList.add("is-err");
        statusEl.textContent = `校验不匹配 (${hex.slice(0, 12)}...)`;
      }
    } catch (err) {
      statusEl.classList.add("is-err");
      statusEl.textContent = "浏览器不支持本地校验";
    }
  });
}

/* 7. Release Metadata & 75-Model Register with Substring Highlight (Section V) */
async function initData() {
  const expectedShaRef = { value: "" };
  try {
    const meta = await fetch("data/release_meta.json").then((r) => r.json());
    expectedShaRef.value = meta.installer_sha256 || "";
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

  initWorkflowAndSha(expectedShaRef);

  const tbody = document.getElementById("model-table-body");
  const countLbl = document.getElementById("model-count-lbl");
  const statModels = document.getElementById("stat-models");
  const searchInp = document.getElementById("model-search");
  if (!tbody) return;

  let allModels = [];
  let activeMod = "all";

  function renderTable() {
    const q = (searchInp?.value || "").trim();
    const ql = q.toLowerCase();
    const list = allModels.filter((m) => {
      const mod = String(m.modality || "CT").toUpperCase();
      if (activeMod === "hosted") {
        if (!m.hosted_release && !m.has_backup_mirror) return false;
      } else if (activeMod !== "all") {
        if (activeMod === "MRI" ? !mod.includes("MR") : !mod.includes(activeMod)) return false;
      }
      if (!ql) return true;
      const hay = `${m.id} ${m.name} ${m.subproject} ${m.training_data} ${m.metrics} ${m.license} ${(m.clinical_tags || []).join(" ")}`.toLowerCase();
      return hay.includes(ql);
    });

    if (countLbl) countLbl.textContent = `${list.length} / ${allModels.length}`;
    if (!list.length) {
      tbody.innerHTML = `<tr><td colspan="6">未检索到匹配模型，请调整关键词。</td></tr>`;
      return;
    }

    tbody.innerHTML = list.map((m) => {
      const links = [];
      if (m.hosted_release && m.download_url) {
        links.push(`<a class="reg-link" href="${esc(m.download_url)}" target="_blank" rel="noopener">核心主源</a>`);
      } else if (m.upstream_url || m.download_url) {
        links.push(`<a class="reg-link is-sub" href="${esc(m.upstream_url || m.download_url)}" target="_blank" rel="noopener">官方上游</a>`);
      } else {
        links.push(`<span class="reg-link is-sub">软件内拉取</span>`);
      }
      if (m.has_backup_mirror && m.backup_download_url) {
        links.push(`<a class="reg-link" href="${esc(m.backup_download_url)}" target="_blank" rel="noopener">备份镜像</a>`);
      }

      return `<tr>
        <td>
          <span>${highlightText(m.name, q)}</span>
          <span class="reg-id">${highlightText(`${m.id} · ${m.subproject || m.engine}`, q)}</span>
        </td>
        <td class="numeric">${esc(m.modality || "CT")}</td>
        <td class="numeric">${esc(m.structures_count || "—")} 结构 · ≤${esc(m.vram_gb || 6)} GB</td>
        <td>
          <span>${highlightText(m.training_data || "公开学术数据集", q)}</span>
          <span class="reg-metric">${highlightText(m.metrics || "见上游基准", q)}</span>
        </td>
        <td class="numeric">${highlightText(m.license || "Open", q)}</td>
        <td>${links.join("")}</td>
      </tr>`;
    }).join("");
  }

  try {
    const data = await fetch("data/models.json").then((r) => r.json());
    allModels = Array.isArray(data.models) ? data.models : [];
    if (statModels && allModels.length) statModels.textContent = String(allModels.length);
    renderTable();
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6">模型目录载入失败 (${esc(err.message)})</td></tr>`;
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

initMotionChoreography();
initThemeToggle();
initLivingHero3D();
initSplitCurtain();
initAtlasGallery();
initData();
