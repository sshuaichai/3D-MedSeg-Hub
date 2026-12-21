// 3D MedSeg Hub Documentation Site — Interactive WebGL2 Clinical 3D Stage,
// Real 75-Model Directory Explorer, Lightbox Gallery & Clipboard Utilities.

import * as THREE from "../vendor/three/three.module.min.js";
import { GLTFLoader } from "../vendor/three/GLTFLoader.js";
import { OrbitControls } from "../vendor/three/OrbitControls.js";

const PALETTES = {
  radiology:     ["#D55E00", "#0072B2", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#F0E442", "#C0392B"],
  nature_npg:    ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2", "#DC0000"],
  okabe_ito:     ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999"],
  tol_muted:     ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255"],
  high_contrast: ["#0077BB", "#EE7733", "#009988", "#CC3311", "#33BBEE", "#EE3377", "#BBBBBB", "#FFD700"],
};

const SCENES = {
  kits23: {
    url: "./assets/models/kits23_renal.glb",
    poster: "./assets/img/public_ct_kits23_3d.png",
    label: "KiTS23 CT · 肾实质 / 肾肿瘤 / 肾囊肿",
    structures: ["肾实质 (Kidney)", "肾肿瘤 (Tumor)", "肾囊肿 (Cyst)"],
  },
  liver: {
    url: "./assets/models/liver_segments.glb",
    poster: "./assets/img/public_ct_liver_segments_3d.png",
    label: "TotalSeg CT · 肝脏 Couinaud 八段",
    structures: ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"],
  },
  brats: {
    url: "./assets/models/brats_glioma.glb",
    poster: "./assets/img/public_mri_brats_3d.png",
    label: "BraTS MRI · 脑胶质瘤三区分割",
    structures: ["坏死核心", "瘤周水肿", "增强肿瘤"],
  },
};

function buildStudioEnv(renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x0b1220);
  const panels = [
    { pos: [-6, 7, 7], rot: [0.55, -0.6, 0], size: [6, 5], color: 0xfff1db, power: 2.3 },
    { pos: [7, 3, 6], rot: [0.25, 0.75, 0], size: [6, 5], color: 0xdceaff, power: 0.95 },
    { pos: [4, 5, -8], rot: [-0.4, 2.65, 0], size: [5, 4], color: 0xbbd9ff, power: 1.75 },
    { pos: [0, 9, 0], rot: [Math.PI / 2, 0, 0], size: [7, 7], color: 0xffffff, power: 0.7 },
  ];
  for (const p of panels) {
    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(p.size[0], p.size[1]),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(p.color).multiplyScalar(p.power), side: THREE.DoubleSide })
    );
    mesh.position.set(...p.pos);
    mesh.rotation.set(...p.rot);
    envScene.add(mesh);
  }
  const rt = pmrem.fromScene(envScene, 0.04);
  envScene.traverse((o) => { o.geometry?.dispose?.(); o.material?.dispose?.(); });
  pmrem.dispose();
  return rt.texture;
}

class Hero3DStage {
  constructor() {
    this.wrap = document.getElementById("hero-3d-viewport");
    this.canvas = document.getElementById("hero-3d-canvas");
    this.poster = document.getElementById("hero-3d-poster");
    this.statusEl = document.getElementById("hero-3d-status");
    this.legendEl = document.getElementById("hero-3d-legend");

    this.sceneKey = "kits23";
    this.preset = "cinematic";
    this.palette = "radiology";
    this.bgHex = "#000000";
    this.autoRotate = true;
    this.modelRoot = null;
    this.meshes = [];
    this.loadSeq = 0;

    if (!this.wrap || !this.canvas) return;
    try {
      this.initWebGL();
      this.bindControls();
      this.loadScene("kits23");
    } catch (err) {
      if (this.statusEl) this.statusEl.textContent = "静态 3D 渲染预览模式";
      console.warn("WebGL2 fallback to poster:", err);
    }
  }

  initWebGL() {
    const w = Math.max(320, this.wrap.clientWidth);
    const h = Math.max(280, this.wrap.clientHeight);
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: false, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor(new THREE.Color(this.bgHex), 1.0);

    this.scene = new THREE.Scene();
    this.scene.environment = buildStudioEnv(this.renderer);

    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.05, 100);
    this.camera.position.set(0, 0.4, 3.3);

    const key = new THREE.DirectionalLight(0xfff4e6, 1.55);
    key.position.set(3.2, 4.5, 4.2);
    this.scene.add(key);

    const fill = new THREE.DirectionalLight(0xcfe4ff, 0.72);
    fill.position.set(-4.0, 1.8, 2.5);
    this.scene.add(fill);

    const rim = new THREE.DirectionalLight(0x9bcaff, 1.1);
    rim.position.set(0.5, 2.5, -4.5);
    this.scene.add(rim);

    this.scene.add(new THREE.HemisphereLight(0xdceaff, 0x162030, 0.48));

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.autoRotate = this.autoRotate;
    this.controls.autoRotateSpeed = 1.15;
    this.controls.screenSpacePanning = true;

    this.loader = new GLTFLoader();

    const ro = new ResizeObserver(() => {
      const nw = Math.max(200, this.wrap.clientWidth);
      const nh = Math.max(200, this.wrap.clientHeight);
      this.camera.aspect = nw / nh;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(nw, nh, false);
    });
    ro.observe(this.wrap);

    const tick = () => {
      requestAnimationFrame(tick);
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    };
    tick();
  }

  async loadScene(key) {
    const cfg = SCENES[key] || SCENES.kits23;
    this.sceneKey = key;
    const seq = ++this.loadSeq;

    document.querySelectorAll("[data-hero-scene]").forEach((b) => {
      b.classList.toggle("active", b.dataset.heroScene === key);
    });
    if (this.poster) {
      this.poster.src = cfg.poster;
      this.poster.classList.remove("hidden");
    }
    if (this.statusEl) this.statusEl.textContent = `加载真实 3D 模型: ${cfg.label}...`;

    try {
      const gltf = await this.loader.loadAsync(cfg.url);
      if (seq !== this.loadSeq) return;
      if (this.modelRoot) {
        this.scene.remove(this.modelRoot);
        this.modelRoot.traverse((o) => {
          if (o.isMesh) {
            o.geometry?.dispose?.();
            if (Array.isArray(o.material)) o.material.forEach((m) => m.dispose?.());
            else o.material?.dispose?.();
          }
        });
      }

      const root = gltf.scene;
      const box = new THREE.Box3().setFromObject(root);
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      const maxDim = Math.max(size.x, size.y, size.z, 1e-3);
      const scale = 2.05 / maxDim;
      root.scale.setScalar(scale);
      root.position.copy(center).multiplyScalar(-scale);

      this.meshes = [];
      root.traverse((obj) => {
        if (obj.isMesh) {
          obj.geometry?.computeVertexNormals?.();
          this.meshes.push(obj);
        }
      });

      this.modelRoot = root;
      this.scene.add(root);
      this.applyStyle();
      this.resetCamera();

      if (this.poster) this.poster.classList.add("hidden");
      if (this.statusEl) this.statusEl.textContent = `WebGL2 PBR 实时交互 · ${cfg.label}`;
    } catch (err) {
      if (this.statusEl) this.statusEl.textContent = `3D 渲染预览 · ${cfg.label}`;
      console.warn("GLB load failed:", err);
    }
  }

  applyStyle() {
    const colors = PALETTES[this.palette] || PALETTES.radiology;
    const cfg = SCENES[this.sceneKey] || SCENES.kits23;
    this.meshes.forEach((mesh, idx) => {
      const hex = colors[idx % colors.length];
      const isShell = this.preset === "shell";
      const isSolid = this.preset === "solid";
      const isWire = this.preset === "wire";
      const isPrimaryOrgan = idx === 0 && this.meshes.length > 1;
      const opacity = isShell ? (isPrimaryOrgan ? 0.24 : 0.96) : 1.0;

      const mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(hex),
        roughness: isSolid ? 0.42 : (isShell ? 0.16 : 0.24),
        metalness: 0.04,
        clearcoat: isSolid ? 0.25 : 0.78,
        clearcoatRoughness: 0.14,
        transparent: opacity < 0.99,
        opacity,
        depthWrite: opacity >= 0.95,
        wireframe: isWire,
        side: opacity < 0.99 ? THREE.DoubleSide : THREE.FrontSide,
      });
      if (mesh.material && mesh.material.dispose) mesh.material.dispose();
      mesh.material = mat;
    });

    if (this.legendEl) {
      this.legendEl.innerHTML = cfg.structures
        .map((name, i) => {
          const hex = colors[i % colors.length];
          return `<span class="legend-chip"><span class="legend-dot" style="background:${hex};"></span>${name}</span>`;
        })
        .join("");
    }
  }

  setBackground(hex) {
    this.bgHex = hex;
    if (this.wrap) this.wrap.style.background = hex;
    if (this.renderer) {
      this.renderer.setClearColor(new THREE.Color(hex), 1.0);
      this.renderer.toneMappingExposure = hex.toUpperCase() === "#FFFFFF" ? 1.14 : 1.08;
    }
    document.querySelectorAll("[data-hero-bg]").forEach((b) => {
      b.classList.toggle("active", b.dataset.heroBg.toUpperCase() === hex.toUpperCase());
    });
  }

  resetCamera() {
    if (!this.camera || !this.controls) return;
    this.camera.position.set(0.45, 0.35, 3.25);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  bindControls() {
    document.querySelectorAll("[data-hero-scene]").forEach((btn) => {
      btn.addEventListener("click", () => this.loadScene(btn.dataset.heroScene));
    });
    document.querySelectorAll("[data-hero-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.preset = btn.dataset.heroPreset;
        document.querySelectorAll("[data-hero-preset]").forEach((b) => b.classList.toggle("active", b === btn));
        this.applyStyle();
      });
    });
    document.getElementById("hero-palette-sel")?.addEventListener("change", (e) => {
      this.palette = e.target.value;
      this.applyStyle();
    });
    document.querySelectorAll("[data-hero-bg]").forEach((btn) => {
      btn.addEventListener("click", () => this.setBackground(btn.dataset.heroBg));
    });
    document.getElementById("btn-hero-spin")?.addEventListener("click", (e) => {
      this.autoRotate = !this.autoRotate;
      if (this.controls) this.controls.autoRotate = this.autoRotate;
      e.currentTarget.classList.toggle("active", this.autoRotate);
    });
    document.getElementById("btn-hero-reset")?.addEventListener("click", () => this.resetCamera());
  }
}

// Curated Gallery Tabs + Lightbox
const GALLERY_ITEMS = [
  { cat: "3d", tag: "PBR · CINEMATIC", img: "./assets/img/surgical_3d_showcase.png", title: "Radiology 电影级多器官 3D 重建", desc: "真实 CT 分割网格 + 软阴影 + 清漆次表面散射材质，支持自由旋转与 VR 切面剖切。" },
  { cat: "3d", tag: "PBR · SHELL", img: "./assets/img/surgical_shell.png", title: "透壳（Shell）血管与深部病灶凸显", desc: "半透明脏器外壳与高对比病灶/血管内部结构叠加，助力术前路径规划。" },
  { cat: "3d", tag: "PBR · VASCULAR", img: "./assets/img/surgical_vascular.png", title: "血管与骨骼精细分离视图", desc: "一键隐藏软组织，专注观察主动脉、门静脉、肺血管与骨性解剖标志。" },
  { cat: "ct", tag: "CT · KiTS23", img: "./assets/img/public_ct_kits23_3d.png", title: "肾脏 + 肾肿瘤 + 肾囊肿 3D 分割", desc: "基于 KiTS23 489 例增强 CT 训练的 nnU-Net v2 权重，托管于 weights-v1.0 自动下载。" },
  { cat: "ct", tag: "CT · COUINAUD 8", img: "./assets/img/public_ct_liver_segments_3d.png", title: "肝脏 Couinaud 八段精准分区", desc: "支持按 S1–S8 单段勾选开关、独立改色及体积 (mL) 自动定量统计。" },
  { cat: "ct", tag: "CT · FULL BODY 3D", img: "./assets/img/real_3d_render_oblique.png", title: "TotalSeg v3 胸腹多脏器与大血管 3D 重建", desc: "1.5 mm 高清 CT 一次分割 117 项脏器、骨骼与大血管，支持 STL 网格与 Blender 离线脚本导出。" },
  { cat: "mri", tag: "MRI · BraTS 4-SEQ", img: "./assets/img/public_mri_brats_3d.png", title: "多序列脑胶质瘤 MRI（T1/T1ce/T2/FLAIR）", desc: "支持四序列一键切换，同步分割坏死核心、瘤周水肿与增强肿瘤区域。" },
  { cat: "mri", tag: "MRI · 57 ORGANS", img: "./assets/img/public_mri_abdomen_3d.png", title: "TotalSeg MRI 腹部 50+ 脏器全身分割", desc: "自动识别 MRI 灰度动态范围，免手动调窗即获清晰软组织对比度。" },
  { cat: "mri", tag: "MRI · ACDC", img: "./assets/img/public_acdc_cardiac_mri_fusion.png", title: "心脏 MRI 左右心室与心肌分割", desc: "精准勾画左室腔、心肌与右室腔，输出体积与形态学定量指标。" },
  { cat: "us", tag: "US · CAMUS", img: "./assets/img/public_us_camus_cardiac_fusion.png", title: "心脏超声（CAMUS 四腔心）ONNX / nnU-Net", desc: "内置公开超声权重，支持保留原始灰阶动态范围的实时 2D+3D 叠加展示。" },
  { cat: "us", tag: "US · BUSI", img: "./assets/img/public_us_busi_hf_onnx_fusion.png", title: "乳腺超声病灶分割（BUSI）", desc: "轻量级 ONNX 与 nnU-Net 双方案可选，支持多模型联合并集/投票融合。" },
  { cat: "ct", tag: "CT · SYNAPSE", img: "./assets/img/public_ct_synapse_3d.png", title: "Synapse / BTCV 腹部八脏器", desc: "公开腹部基准数据集适配权重，托管于 GitHub Releases 一键推理自动拉取。" },
];

function initGallery() {
  const grid = document.getElementById("showcase-grid");
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-cap");
  if (!grid) return;

  const render = (cat) => {
    const list = cat === "all" ? GALLERY_ITEMS : GALLERY_ITEMS.filter((x) => x.cat === cat);
    grid.innerHTML = list
      .map(
        (it) => `
        <article class="shot-card" data-src="${it.img}" data-cap="${it.title} — ${it.desc}">
          <div class="shot-media"><img src="${it.img}" alt="${it.title}" loading="lazy" /></div>
          <div class="shot-body">
            <span class="shot-tag">${it.tag}</span>
            <h4 class="shot-title">${it.title}</h4>
            <p class="shot-desc">${it.desc}</p>
          </div>
        </article>`
      )
      .join("");
    grid.querySelectorAll(".shot-card").forEach((card) => {
      card.addEventListener("click", () => {
        if (!lb || !lbImg) return;
        lbImg.src = card.dataset.src;
        if (lbCap) lbCap.textContent = card.dataset.cap || "";
        lb.classList.add("open");
      });
    });
  };

  document.querySelectorAll("[data-gal-cat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-gal-cat]").forEach((b) => b.classList.toggle("active", b === btn));
      render(btn.dataset.galCat);
    });
  });

  lb?.addEventListener("click", () => lb.classList.remove("open"));
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") lb?.classList.remove("open");
  });
  render("all");
}

// Interactive 75-Model Catalog Explorer
async function initModelCatalog() {
  const tbody = document.getElementById("model-table-body");
  const countEl = document.getElementById("catalog-count");
  const searchEl = document.getElementById("catalog-search");
  if (!tbody) return;

  let allModels = [];
  let activeMod = "all";

  try {
    const resp = await fetch("./data/models.json");
    const data = await resp.json();
    allModels = data.models || [];
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;padding:24px;color:var(--ink-muted);">无法加载模型清单，请查看 GitHub 仓库 registry/models.json</td></tr>`;
    return;
  }

  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");

  const render = () => {
    const q = (searchEl?.value || "").trim().toLowerCase();
    const filtered = allModels.filter((m) => {
      const mod = String(m.modality || "CT").toUpperCase();
      if (activeMod === "CT" && !mod.includes("CT")) return false;
      if (activeMod === "MR" && !mod.includes("MR")) return false;
      if (activeMod === "US" && !mod.includes("US")) return false;
      if (activeMod === "RELEASE" && !m.hosted_release) return false;
      if (!q) return true;
      const hay = `${m.id} ${m.name} ${m.subproject} ${m.license} ${m.training_data} ${(m.clinical_tags || []).join(" ")}`.toLowerCase();
      return hay.includes(q);
    });

    if (countEl) countEl.textContent = `显示 ${filtered.length} / ${allModels.length} 项公开模型`;
    tbody.innerHTML = filtered
      .map((m) => {
        const mod = String(m.modality || "CT").toUpperCase();
        const modCls = mod.includes("MR") ? "badge-mr" : (mod.includes("US") ? "badge-us" : "badge-ct");
        const srcLink = m.hosted_release
          ? `<a class="badge badge-rel" href="${esc(m.download_url)}" target="_blank" rel="noopener">Releases 自动下载 ⬇</a>`
          : m.upstream_url
          ? `<a class="badge badge-lic" href="${esc(m.upstream_url)}" target="_blank" rel="noopener">官方上游自动拉取 ↗</a>`
          : `<span class="badge badge-lic">${esc(m.download_mode || "自动/社区")}</span>`;
        const cohort = m.training_data ? esc(m.training_data).slice(0, 72) : "—";
        const metric = m.metrics ? `<div style="margin-top:3px;color:var(--teal);font-size:11.5px;">${esc(m.metrics).slice(0, 82)}</div>` : "";
        return `
          <tr>
            <td>
              <div class="m-name">${esc(m.name)}</div>
              <div class="m-id">${esc(m.id)} · ${esc(m.subproject)}</div>
            </td>
            <td><span class="badge ${modCls}">${esc(mod)}</span></td>
            <td style="font-family:var(--font-mono);white-space:nowrap;">${m.structures_count || "—"} 结构 · ≤${m.vram_gb || 6}GB</td>
            <td><div style="color:var(--ink-secondary);">${cohort}</div>${metric}</td>
            <td><span class="badge badge-lic">${esc(m.license || "Open")}</span></td>
            <td>${srcLink}</td>
          </tr>`;
      })
      .join("");
  };

  document.querySelectorAll("[data-mod-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeMod = btn.dataset.modFilter;
      document.querySelectorAll("[data-mod-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      render();
    });
  });
  searchEl?.addEventListener("input", render);
  render();
}

// Hydrate exact installer SHA-256 & size from docs/data/release_meta.json
async function initReleaseMeta() {
  try {
    const resp = await fetch("./data/release_meta.json");
    const meta = await resp.json();
    if (meta.installer_sha256) {
      const el = document.getElementById("hero-sha256");
      if (el) el.textContent = meta.installer_sha256;
      const cmd = document.getElementById("sha-verify-cmd");
      if (cmd) {
        cmd.textContent = `Get-FileHash .\\${meta.installer_name} -Algorithm SHA256\n# 预期校验值: ${meta.installer_sha256}`;
      }
    }
    if (meta.installer_size_mb) {
      document.querySelectorAll("[data-installer-size]").forEach((el) => {
        el.textContent = `${meta.installer_size_mb} MB`;
      });
    }
  } catch (_) {}
}

// Theme toggle + Copy buttons + Active TOC highlighting
function initChrome() {
  const root = document.documentElement;
  const saved = (() => { try { return localStorage.getItem("medseg_docs_theme"); } catch (_) { return null; } })();
  if (saved === "light" || saved === "dark") root.setAttribute("data-theme", saved);

  const themeBtn = document.getElementById("btn-theme-toggle");
  const syncThemeBtn = () => {
    if (!themeBtn) return;
    const isLight = root.getAttribute("data-theme") === "light";
    themeBtn.textContent = isLight ? "🌙 深色工作站" : "☀ 浅色纸面";
  };
  syncThemeBtn();
  themeBtn?.addEventListener("click", () => {
    const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("medseg_docs_theme", next); } catch (_) {}
    syncThemeBtn();
  });

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent.trim());
        const old = btn.textContent;
        btn.textContent = "已复制 ✓";
        setTimeout(() => { btn.textContent = old; }, 1600);
      } catch (_) {}
    });
  });

  // Highlight sticky docs TOC on scroll
  const tocLinks = Array.from(document.querySelectorAll(".docs-toc a[href^='#']"));
  if (tocLinks.length && "IntersectionObserver" in window) {
    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            tocLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${entry.target.id}`));
          }
        });
      },
      { rootMargin: "-20% 0px -65% 0px" }
    );
    tocLinks.forEach((a) => {
      const sec = document.querySelector(a.getAttribute("href"));
      if (sec) obs.observe(sec);
    });
  }
}

initChrome();
initReleaseMeta();
new Hero3DStage();
initGallery();
initModelCatalog();
