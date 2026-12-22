// 3D MedSeg Hub v3.0 — Main Application State & Bootstrap
import { apiGet, apiPost, initBridge, openFolder, openLocalPath, pickBatchFolder, pickDicomDir, pickImageFile, pickMaskFile, pickMultiFiles, pickOutputDir, quitForUpdate, toast } from "./api.js";
import {
  applyBestMetricDeduplication,
  detectCrossModelOverlaps,
  getOverlapPolicy,
  getSelectedSubLabels,
  initFlatModalityHome,
  invalidateCatalogCache,
} from "./home_regions.js";
import { mountLabelSelector, selectedSubLabelsMap } from "./label_selector.js";
import { ModelHubUI } from "./models.js";
import { MPRViewer } from "./viewer.js";
import { PBRViewer3D } from "./viewer3d.js";
import { Gallery3DController } from "./gallery3d.js";
import { colorForLabelId, DEFAULT_PALETTE_ID, PUBLICATION_PALETTES } from "./palettes.js";

const state = {
  config: null,
  models: [],
  selectedModel: null,
  modelQueue: [],
  outputs: {},
  legend: [],
  stats: [],
  visibleLabels: null,
  pollTimer: null,
  batchCases: [],
  batchPollTimer: null,
  lastBatchFolder: "",
  lastBatchOutDir: null,
  sessionRestoring: false,
  sessionSaveTimer: null,
  sessionSeq: 0,
  activeBatchCaseId: null,
  completedBatchIds: new Set(),
  skippedBatchIds: new Set(),
  // Session-only Right-Drawer Segmented & Multi-Case Browser (always starts empty & hidden on app launch)
  rbVisible: false,
  rbMode: "idle", // "idle" | "batch" | "browse"
  rbBrowseItems: [],
  rbBrowseImageDir: "",
  rbBrowseLabelDir: "",
  rbBatchDoneOrder: [], // newest-first list of newly completed case IDs in current batch run
  rbBatchMaskMap: new Map(), // case_id -> mask_path from live completion
  rbLimit: "20", // "10" | "20" | "50" | "100" | "all"
  rbFilter: "segmented", // "segmented" | "all"
  rbSearch: "",
  rbPage: 1,
  rbPageSize: 100,
  currentMaskPath: null,
  canDeleteMask: false,
  serverPreviewToken: 0,
  previewSeq: 0,
  importGen: 0,
  singleRunGen: 0,
  batchGen: 0,
  activeRunKind: null,
  livePreviewPaused: false,
  lastAutoPreviewSeq: 0,
  lastAutoActiveSeq: 0,
  isDemoLoaded: false,
  livePreviewInFlight: false,
  pendingLiveCase: null,
  lastBatchSnapshot: null,
  dlAllPollTimer: null,
  sequences: [],
  activeSequence: "",
  paletteId: DEFAULT_PALETTE_ID,
  customLabelColors: {},
  bg3dColor: "#000000",
};

const viewer3d = new PBRViewer3D((plane, frac) => {
  viewer.setSliceFractionFrom3D(plane, frac);
});
const viewer = new MPRViewer(
  (txt) => {
    document.getElementById("hud-voxel").textContent = txt;
  },
  (plane, frac) => {
    viewer3d.syncSliceFraction(plane, frac);
  }
);
const gallery3d = new Gallery3DController();
async function reloadModelsAndCatalog() {
  invalidateCatalogCache();
  const refreshed = await apiGet("/api/models");
  state.models = refreshed.models || [];
  modelHub.setData(null, state.models);
  renderWorkspaceMultiModelList();
  if (homeFlatController && typeof homeFlatController.refresh === "function") {
    homeFlatController.refresh();
  }
}

function isScanRecursive() {
  const sel = document.getElementById("sel-scan-scope");
  return !!(sel && sel.value === "recursive");
}

function collectSessionPayload() {
  const queueIds = (state.modelQueue && state.modelQueue.length)
    ? state.modelQueue.map((m) => m.id)
    : (state.selectedModel ? [state.selectedModel.id] : []);
  const modelIds = homeSelectedIds.size ? Array.from(homeSelectedIds) : queueIds;
  const subMapObj = {};
  selectedSubLabelsMap.forEach((valSet, mid) => {
    if (valSet && valSet.size > 0) subMapObj[mid] = Array.from(valSet);
  });
  return {
    last_batch_folder: state.lastBatchFolder || "",
    scan_recursive: false,
    output_dir: (document.getElementById("inp-output-dir") && document.getElementById("inp-output-dir").value.trim()) || "",
    selected_model_ids: modelIds,
    selected_sublabels: subMapObj,
    label_mode: (document.getElementById("sel-label-mode") && document.getElementById("sel-label-mode").value) || "single_nifti",
    naming_style: (document.getElementById("sel-naming-style") && document.getElementById("sel-naming-style").value) || "nnunet",
    merge_strategy: (document.getElementById("sel-merge-strategy") && document.getElementById("sel-merge-strategy").value) || "union",
    clean_mode: document.getElementById("chk-clean-mode") ? Boolean(document.getElementById("chk-clean-mode").checked) : true,
    skip_existing: document.getElementById("chk-skip-existing") ? Boolean(document.getElementById("chk-skip-existing").checked) : true,
    auto_download: document.getElementById("chk-auto-download") ? Boolean(document.getElementById("chk-auto-download").checked) : true,
    deidentify: document.getElementById("chk-deid") ? Boolean(document.getElementById("chk-deid").checked) : true,
    live_preview_mode: (document.getElementById("sel-live-preview") && document.getElementById("sel-live-preview").value) || "off",
    theme: document.documentElement.getAttribute("data-theme") || "darcula",
    palette_id: state.paletteId || DEFAULT_PALETTE_ID,
    custom_label_colors: state.customLabelColors || {},
    bg_3d_color: state.bg3dColor || "#000000",
    session_seq: ++state.sessionSeq,
  };
}

function persistSessionNow() {
  if (state.sessionRestoring) return;
  const payload = collectSessionPayload();
  const body = JSON.stringify(payload);
  if (window.medsegBridge && typeof window.medsegBridge.saveSession === "function") {
    try {
      window.medsegBridge.saveSession(body);
      return;
    } catch {}
  }
  apiPost("/api/session/save", payload, 8000).catch(() => {});
}

function flushSessionSync() {
  if (state.sessionRestoring) return;
  clearTimeout(state.sessionSaveTimer);
  try {
    const body = JSON.stringify(collectSessionPayload());
    if (window.medsegBridge && typeof window.medsegBridge.saveSession === "function") {
      window.medsegBridge.saveSession(body);
      return;
    }
    if (navigator.sendBeacon) {
      navigator.sendBeacon("/api/session/save", new Blob([body], { type: "application/json" }));
    }
  } catch {}
}

window.addEventListener("beforeunload", flushSessionSync);
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") flushSessionSync();
});

function scheduleSessionSave(immediate = false) {
  if (state.sessionRestoring) return;
  clearTimeout(state.sessionSaveTimer);
  if (immediate || (window.medsegBridge && typeof window.medsegBridge.saveSession === "function")) {
    persistSessionNow();
  } else {
    state.sessionSaveTimer = setTimeout(persistSessionNow, 60);
  }
}

window.__collectSessionPayload = () => (state.sessionRestoring ? null : collectSessionPayload());

const modelHub = new ModelHubUI(
  (m) => {
    selectModel(m);
    switchView("workspace");
    scheduleSessionSave();
    toast(`已选中模型：${m.name}`);
  },
  (m) => {
    if (!state.modelQueue.some((x) => x.id === m.id)) {
      state.modelQueue.push(m);
      homeSelectedIds.add(m.id);
      renderQueueChips();
      updateHomeSummary();
      scheduleSessionSave();
      toast(`已加入分割队列：${m.name}（共 ${state.modelQueue.length} 项）`);
    } else {
      toast(`已在队列中：${m.name}`);
    }
  },
  reloadModelsAndCatalog
);

function renderWorkspaceMultiModelList() {
  const listEl = document.getElementById("ws-multi-model-list");
  if (!listEl) return;
  const q = ((document.getElementById("ws-multi-model-search") && document.getElementById("ws-multi-model-search").value) || "").trim().toLowerCase();
  const checkedIds = new Set(state.modelQueue.map((x) => x.id));

  // Show installed runnable models first (sorted by modality: CT -> MRI -> US)
  const modRank = (m) => {
    const u = String(m.modality || "CT").toUpperCase();
    if (u.startsWith("CT")) return 0;
    if (u.startsWith("MR")) return 1;
    return 2;
  };
  const candidates = (state.models || [])
    .filter((m) => {
      if (!m || m.id === "custom_nnunet_template") return false;
      if (q) {
        const hay = `${m.id} ${m.name} ${m.task} ${m.modality} ${(m.clinical_tags || []).join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    })
    .sort((a, b) => {
      const ca = checkedIds.has(a.id) ? 0 : 1;
      const cb = checkedIds.has(b.id) ? 0 : 1;
      if (ca !== cb) return ca - cb;
      const ia = a.installed ? 0 : 1;
      const ib = b.installed ? 0 : 1;
      if (ia !== ib) return ia - ib;
      return modRank(a) - modRank(b);
    });

  listEl.innerHTML = "";
  candidates.forEach((m) => {
    const lbl = document.createElement("label");
    lbl.style.cssText = "display:flex;align-items:center;gap:6px;padding:3px 5px;border-radius:4px;cursor:pointer;";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = checkedIds.has(m.id);
    cb.addEventListener("change", () => {
      if (cb.checked) {
        // If user had a single selectedModel not yet in modelQueue, keep it when adding a second model!
        if (!state.modelQueue.length && state.selectedModel && state.selectedModel.id !== m.id) {
          state.modelQueue.push(state.selectedModel);
          homeSelectedIds.add(state.selectedModel.id);
        }
        if (!state.modelQueue.some((x) => x.id === m.id)) state.modelQueue.push(m);
        homeSelectedIds.add(m.id);
        if (!state.selectedModel) {
          state.selectedModel = m;
          document.getElementById("sel-model-name").textContent = m.name;
          document.getElementById("sel-model-meta").textContent = `${m.modality} · ${m.structures_count} 结构 · ${m.status_label} · ≥${m.vram_gb}GB`;
        }
      } else {
        state.modelQueue = state.modelQueue.filter((x) => x.id !== m.id);
        homeSelectedIds.delete(m.id);
        selectedSubLabelsMap.delete(m.id);
        if (state.modelQueue.length) {
          state.selectedModel = state.modelQueue[0];
          document.getElementById("sel-model-name").textContent = state.selectedModel.name;
          document.getElementById("sel-model-meta").textContent = `${state.selectedModel.modality} · ${state.selectedModel.structures_count} 结构 · ${state.selectedModel.status_label} · ≥${state.selectedModel.vram_gb}GB`;
        } else {
          state.selectedModel = null;
          document.getElementById("sel-model-name").textContent = "未选择模型（请在下方勾选）";
          document.getElementById("sel-model-meta").textContent = "支持勾选 1 个或多个模型联合推理并合并标签";
        }
      }
      renderQueueChips();
      updateHomeSummary();
      scheduleSessionSave();
    });
    const txt = document.createElement("span");
    txt.style.cssText = "overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;";
    const statusDot = m.installed ? "●" : "○";
    txt.textContent = `${statusDot} [${m.modality || "CT"}] ${m.name}`;
    txt.title = `${m.name}\n${m.metrics || ""}`;
    lbl.appendChild(cb);
    lbl.appendChild(txt);
    listEl.appendChild(lbl);
  });
}

function renderQueueChips() {
  const wrap = document.getElementById("queue-chips");
  if (!wrap) return;
  wrap.innerHTML = "";
  if (!state.modelQueue.length) {
    renderWorkspaceMultiModelList();
    return;
  }
  const hasAnySub = state.modelQueue.some((m) => getSelectedSubLabels(m.id).length > 0);
  if (state.modelQueue.length <= 1 && !hasAnySub) {
    renderWorkspaceMultiModelList();
    return;
  }
  if (state.modelQueue.length > 1) {
    const infoChip = document.createElement("span");
    infoChip.className = "mtag";
    infoChip.style.cssText = "background:rgba(63,185,80,0.16);color:#3fb950;border:1px solid rgba(63,185,80,0.35);font-weight:600;";
    infoChip.textContent = `联合推理 ${state.modelQueue.length} 模型 → 合并标签`;
    wrap.appendChild(infoChip);
  }
  state.modelQueue.forEach((m) => {
    const subs = getSelectedSubLabels(m.id);
    const chip = document.createElement("span");
    chip.className = "mtag badge-ready";
    chip.style.cursor = "pointer";
    chip.title = subs.length ? `${m.name}\n已选子标签: ${subs.join(", ")}（点击从队列移除）` : `${m.name}（点击从队列移除）`;
    chip.textContent = subs.length ? `${m.id} (${subs.length}子标签) ×` : `${m.name.slice(0, 18)} ×`;
    chip.addEventListener("click", () => {
      state.modelQueue = state.modelQueue.filter((x) => x.id !== m.id);
      homeSelectedIds.delete(m.id);
      selectedSubLabelsMap.delete(m.id);
      if (state.modelQueue.length) {
        state.selectedModel = state.modelQueue[0];
        document.getElementById("sel-model-name").textContent = state.selectedModel.name;
        document.getElementById("sel-model-meta").textContent = `${state.selectedModel.modality} · ${state.selectedModel.structures_count} 结构 · ${state.selectedModel.status_label} · ≥${state.selectedModel.vram_gb}GB`;
      } else {
        state.selectedModel = null;
        document.getElementById("sel-model-name").textContent = "未选择模型（请在下方勾选）";
        document.getElementById("sel-model-meta").textContent = "支持勾选 1 个或多个模型联合推理并合并标签";
      }
      renderQueueChips();
      updateHomeSummary();
      scheduleSessionSave();
    });
    wrap.appendChild(chip);
  });
  renderWorkspaceMultiModelList();
}

function applyTheme(theme) {
  const valid = ["darcula", "github-dark", "github-light", "sakura-pink", "lavender-dream"];
  const t = valid.includes(theme) ? theme : "darcula";
  document.documentElement.setAttribute("data-theme", t);
  try { localStorage.setItem("medseg_theme", t); } catch {}
  document.querySelectorAll("[data-theme-set]").forEach((b) => {
    b.classList.toggle("active", b.dataset.themeSet === t);
  });
  const sel = document.getElementById("set-theme");
  if (sel) sel.value = t;
}

let currentViewName = "workspace";
let prevViewName = "workspace";

function switchView(name) {
  if (name !== currentViewName) {
    prevViewName = currentViewName;
    currentViewName = name;
  }
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  if (name === "gallery") {
    gallery3d.onEnterGalleryView();
  } else {
    gallery3d.stopAnimation();
  }
}

function getLivePreviewMode() {
  return (document.getElementById("sel-live-preview") && document.getElementById("sel-live-preview").value) || "2d_3d";
}

function updateHomeWorkspaceButtons(batchSnap = state.lastBatchSnapshot) {
  const btnTop = document.getElementById("btn-home-return-ws");
  const btnProceed = document.getElementById("btn-home-proceed");
  const isBatchRunning = state.activeRunKind === "batch";
  const isSingleRunning = state.activeRunKind === "single";
  const isRunning = isBatchRunning || isSingleRunning;
  const hasQueue = state.batchCases.length > 0;
  const hasSingle = !!viewer.shape;

  if (btnTop) {
    if (isBatchRunning) {
      const succ = (batchSnap && batchSnap.succeeded) || 0;
      const skip = (batchSnap && batchSnap.skipped) || 0;
      btnTop.textContent = `⚡ 回到推理中页面（成功 ${succ} · 跳过 ${skip}）→`;
      btnTop.style.background = "#238636";
      btnTop.style.borderColor = "#2ea043";
      btnTop.style.color = "#ffffff";
    } else if (isSingleRunning) {
      btnTop.textContent = "⚡ 回到正在分割页面 →";
      btnTop.style.background = "#238636";
      btnTop.style.borderColor = "#2ea043";
      btnTop.style.color = "#ffffff";
    } else if (hasQueue) {
      btnTop.textContent = `返回推理工作台（${state.batchCases.length} 例队列）→`;
      btnTop.style.background = "";
      btnTop.style.borderColor = "";
      btnTop.style.color = "";
    } else if (hasSingle) {
      btnTop.textContent = "返回当前影像工作台 →";
      btnTop.style.background = "";
      btnTop.style.borderColor = "";
      btnTop.style.color = "";
    } else {
      btnTop.textContent = "直接进入工作台 →";
      btnTop.style.background = "";
      btnTop.style.borderColor = "";
      btnTop.style.color = "";
    }
  }
  if (btnProceed) {
    if (isRunning) {
      btnProceed.textContent = "⚡ 回到正在进行的推理页面 →";
    } else if (hasQueue || hasSingle) {
      btnProceed.textContent = "进入推理工作台（保留当前队列/影像）→";
    } else {
      btnProceed.textContent = "进入工作台载入影像并分割 →";
    }
  }
}

function updateLivePreviewPill() {
  const pill = document.getElementById("live-preview-pill");
  if (!pill) return;
  if (state.activeRunKind !== "batch") {
    pill.style.display = "none";
    return;
  }
  pill.style.display = "inline-flex";
  const mode = getLivePreviewMode();
  if (mode === "off") {
    pill.textContent = "静默挂机中（点击开启实时预览）";
    pill.style.borderColor = "var(--border-subtle)";
    pill.style.color = "var(--text-muted)";
  } else if (state.livePreviewPaused) {
    pill.textContent = "⏸ 已暂停实时跟随（点此恢复最新病例）";
    pill.style.borderColor = "#d29922";
    pill.style.color = "#e3b341";
  } else {
    const modeTag = mode === "2d_3d" ? "2D+3D" : "仅2D";
    const curTag = state.activeBatchCaseId ? ` · ${state.activeBatchCaseId}` : "";
    pill.textContent = `● 实时预览 ${modeTag}${curTag}`;
    pill.style.borderColor = "#3fb950";
    pill.style.color = "#3fb950";
  }
}

function goHomeWelcome() {
  switchView("workspace");
  document.getElementById("mpr-shell").classList.remove("active");
  document.getElementById("welcome-screen").style.display = "flex";
  updateHomeWorkspaceButtons();
}

function setDisplayMode(mode) {
  const valid = ["image", "overlay", "mask_only"];
  const m = valid.includes(mode) ? mode : "overlay";
  viewer.displayMode = m;
  viewer.maskOnly = m === "mask_only";
  document.querySelectorAll("[data-dmode]").forEach((b) => b.classList.toggle("active", b.dataset.dmode === m));
  document.querySelectorAll(".vp-stage[data-plane]").forEach((st) => st.classList.toggle("checkerboard", viewer.maskOnly));
  viewer.refreshAll();
}

function selectModel(m) {
  state.selectedModel = m;
  if (!state.modelQueue.some((x) => x.id === m.id)) {
    state.modelQueue = [m];
  }
  renderQueueChips();
  document.getElementById("sel-model-name").textContent = m.name;
  document.getElementById("sel-model-meta").textContent = `${m.modality} · ${m.structures_count} 结构 · ${m.status_label} · ≥${m.vram_gb}GB`;
  const chkFast = document.getElementById("chk-fast");
  if (chkFast) {
    const canFast = m.id === "ts_total" || m.id === "ts_total_mr";
    chkFast.disabled = !canFast;
    if (!canFast) chkFast.checked = false;
  }
  document.getElementById("step-2").classList.add("done");
  document.getElementById("step-num-2").textContent = "✓";
  document.getElementById("step-3").classList.add("active");
  const wsLs = document.getElementById("ws-label-selector");
  if (wsLs) {
    mountLabelSelector(wsLs, m.id, () => {
      renderQueueChips();
      updateHomeSummary();
      scheduleSessionSave();
    });
  }
  scheduleSessionSave();
}

function showWorkspaceMPR() {
  document.getElementById("welcome-screen").style.display = "none";
  document.getElementById("mpr-shell").classList.add("active");
  updateLivePreviewPill();
  if (state.pendingLiveCase && !state.livePreviewPaused && getLivePreviewMode() !== "off") {
    const nxt = state.pendingLiveCase;
    state.pendingLiveCase = null;
    enqueueLiveBatchPreview(nxt);
  }
}

function renderOrgansAndStats(legend, stats, bio) {
  state.legend = legend || [];
  state.stats = stats || [];
  state.visibleLabels = new Set(state.legend.map((x) => x.label_id));

  const byId = {};
  (stats || []).forEach((r) => { byId[r.label_id] = r; });

  const list = document.getElementById("organ-list");
  list.innerHTML = "";
  document.getElementById("organ-count-pill").textContent = `${state.legend.length} 结构`;

  state.legend.forEach((item) => {
    const st = byId[item.label_id];
    const row = document.createElement("div");
    row.className = "organ-item";
    const vol = st ? `${st.volume_ml} mL` : "-";
    const effColor = colorForLabelId(item.label_id, state.paletteId, state.customLabelColors);
    row.innerHTML = `
      <input type="checkbox" class="organ-vis-chk" checked data-lid="${item.label_id}" style="accent-color:${effColor};" />
      <input type="color" class="organ-color-picker" value="${effColor}" title="点击自定义「${item.zh}」的 2D 切片与 3D 建模颜色" />
      <span class="organ-name" title="${item.zh} (${item.en})">${item.zh}</span>
      <span class="organ-vol">${vol}</span>
    `;
    const chk = row.querySelector(".organ-vis-chk");
    chk.addEventListener("click", (e) => {
      e.stopPropagation();
      if (chk.checked) state.visibleLabels.add(item.label_id);
      else state.visibleLabels.delete(item.label_id);
      viewer.visibleLabels = state.visibleLabels;
      viewer.refreshAll();
      viewer3d.syncVisibleLabels(state.visibleLabels);
    });
    const colInp = row.querySelector(".organ-color-picker");
    colInp.addEventListener("click", (e) => e.stopPropagation());
    colInp.addEventListener("input", (e) => {
      const hex = String(e.target.value || "").toUpperCase();
      state.customLabelColors[String(item.label_id)] = hex;
      chk.style.accentColor = hex;
      viewer3d.setPalette(state.paletteId, state.customLabelColors);
    });
    colInp.addEventListener("change", () => {
      applyPaletteSync(state.paletteId, state.customLabelColors, false);
    });
    row.addEventListener("click", () => {
      if (st && st.centroid_voxel) {
        viewer.jumpToVoxel(st.centroid_voxel[0], st.centroid_voxel[1], st.centroid_voxel[2]);
      }
    });
    list.appendChild(row);
  });
  viewer3d.setPalette(state.paletteId, state.customLabelColors);

  if (bio) {
    const lines = [`检出结构：<b>${bio.total_structures || state.legend.length}</b> 个 · 总体积 <b>${bio.total_segmented_volume_ml || 0} mL</b>`];
    if (bio.hepatic && bio.hepatic.liver_volume_ml) {
      lines.push(`肝脏：${bio.hepatic.liver_volume_ml} mL${bio.hepatic.liver_mean_hu !== undefined ? ` / ${bio.hepatic.liver_mean_hu} HU` : ""}`);
    }
    if (bio.pulmonary && bio.pulmonary.total_lung_volume_ml) {
      const laa = bio.pulmonary.laa_950_pct !== undefined ? ` · LAA-950%: ${bio.pulmonary.laa_950_pct}%` : "";
      lines.push(`双肺：${bio.pulmonary.total_lung_volume_ml} mL${laa}`);
    }
    if (bio.symmetry && bio.symmetry.length) {
      const s = bio.symmetry[0];
      lines.push(`对称性(${s.organ_zh})：不对称率 ${s.asymmetry_pct}%`);
    }
    if (bio.notes && bio.notes.length) {
      lines.push(`<span style="color:var(--status-pending);">${bio.notes[0]}</span>`);
    }
    document.getElementById("bio-box").innerHTML = lines.join("<br/>");
  }
}

function updateMaskActionButtons() {
  const hasImg = !!viewer.shape;
  const hasMask = state.legend.length > 0 || !!state.currentMaskPath;
  const btnClr = document.getElementById("btn-clear-mask");
  const btnDel = document.getElementById("btn-delete-mask");
  const btnReseg = document.getElementById("btn-reseg-current");
  if (btnClr) btnClr.disabled = !hasMask;
  if (btnDel) btnDel.disabled = !state.canDeleteMask;
  if (btnReseg) btnReseg.disabled = !hasImg;
}

function resetMaskUI(switchToImageMode = true) {
  state.legend = [];
  state.stats = [];
  state.visibleLabels = null;
  state.currentMaskPath = null;
  state.canDeleteMask = false;
  viewer.visibleLabels = null;
  viewer3d.visibleLabels = null;
  const list = document.getElementById("organ-list");
  if (list) list.innerHTML = `<div style="color:var(--text-muted);font-size:12px;padding:12px;text-align:center;">当前图像无标签。可点击左侧「载入已有标签」查看，或选择模型后点击「重跑当前 / 开始分割」。</div>`;
  const pill = document.getElementById("organ-count-pill");
  if (pill) pill.textContent = "0 结构";
  const bioBox = document.getElementById("bio-box");
  if (bioBox) bioBox.textContent = "临床衍生指标将在完成分割后自动汇总（肺气肿指数 LAA-950%、肝脾密度差、双侧不对称率、椎体 HU）。";
  updateExportButtons({});
  updateMaskActionButtons();
  if (switchToImageMode && viewer.shape) {
    setDisplayMode("image");
  } else {
    viewer.refreshAll();
  }
  viewer3d.clearAll();
}

function updateExportButtons(outputs) {
  state.outputs = outputs || {};
  document.getElementById("btn-export-render3d").disabled = !state.legend.length;
  document.getElementById("btn-export-separate").disabled = !state.legend.length;
  document.getElementById("btn-export-trans").disabled = !state.legend.length;
  document.getElementById("btn-export-blender").disabled = !state.legend.length;
  document.getElementById("btn-open-report").disabled = !state.outputs.html_report_path;
  document.getElementById("btn-open-excel").disabled = !state.outputs.excel_path;
  document.getElementById("btn-open-outdir").disabled = !state.outputs.output_dir;
  if (state.outputs.phi_clean) {
    document.getElementById("hud-phi").textContent = "🔒 原 DICOM SHA-256 零变动 · 输出已脱敏且背景透明";
  }
  updateMaskActionButtons();
}

async function handleLoadPath(path) {
  if (!path) return;
  try {
    toast("正在只读加载影像...");
    const res = await apiPost("/api/load-image", { path });
    if (res.needs_series_choice) {
      const chosen = res.series[0];
      toast(`检测到 ${res.series.length} 个 DICOM 序列，已选主序列：${chosen.series_description}`);
      return await handleLoadSeries(path, chosen.series_uid);
    }
    applyLoadedImage(res);
  } catch (e) {
    toast(e.message, true);
  }
}

async function handleLoadSeries(path, seriesUid) {
  const res = await apiPost("/api/load-image", { path, series_uid: seriesUid });
  applyLoadedImage(res);
}

function applyLoadedImage(res, opts = {}) {
  const preserveBatch = !!opts.preserveBatch;
  state.isDemoLoaded = !!opts.isDemo;
  if (!preserveBatch && state.activeRunKind !== "batch") {
    state.batchCases = [];
    state.activeBatchCaseId = null;
    renderBatchPanel();
  }
  showWorkspaceMPR();
  viewer.visibleLabels = null;
  viewer3d.visibleLabels = null;
  viewer3d.resetClipping();
  if (!opts.keepMaskState) {
    state.legend = [];
    state.stats = [];
    state.currentMaskPath = null;
    state.canDeleteMask = false;
    const list = document.getElementById("organ-list");
    if (list) list.innerHTML = `<div style="color:var(--text-muted);font-size:12px;padding:12px;text-align:center;">分割完成后或载入标签后在此显示各器官色标、显隐开关与体积 (mL)。</div>`;
    const pill = document.getElementById("organ-count-pill");
    if (pill) pill.textContent = "0 结构";
    viewer3d.clearAll();
  }
  setDisplayMode(res.label_only ? "mask_only" : (opts.hasMask ? "overlay" : "image"));
  viewer.setVolume(res.shape, res.zooms, res.wl_center, res.wl_width, res.wl_presets || null, res.default_preset_id || null);
  if ((opts.hasMask || res.label_only) && !opts.defer3d) {
    viewer3d.refresh(false, true);
  }
  if (!preserveBatch) {
    document.getElementById("loaded-info").textContent = `${res.modality} · ${res.shape.join("×")} · 间距 ${res.zooms.join("×")} mm（源只读）`;
  }
  document.getElementById("step-1").classList.remove("active");
  document.getElementById("step-1").classList.add("done");
  document.getElementById("step-num-1").textContent = "✓";
  document.getElementById("step-2").classList.add("active");
  updateMaskActionButtons();
  updateHomeWorkspaceButtons();
  if (!opts.silent) toast("影像加载完成！");
}

async function handleLoadMaskFile(maskPath) {
  if (!maskPath) return;
  const seq = ++state.previewSeq;
  try {
    toast("正在载入标签并叠加至当前影像...");
    const mid = (state.selectedModel && state.selectedModel.id) || "";
    const res = await apiPost("/api/load-mask", { path: maskPath, model_id: mid }, 25000);
    if (seq !== state.previewSeq) return;
    state.currentMaskPath = res.mask_path || maskPath;
    state.canDeleteMask = !!res.can_delete;
    renderOrgansAndStats(res.mask.legend, res.stats, res.biomarkers);
    setDisplayMode(viewer.shape ? "overlay" : "mask_only");
    viewer.refreshAll();
    viewer3d.refresh(false, true);
    updateMaskActionButtons();
    toast(`已载入标签（${res.mask.labels_count} 个结构），可在 2D 与 3D 视口中直接质检！`);
  } catch (e) {
    if (seq === state.previewSeq) toast(e.message, true);
  }
}

function invalidateServerPreviews() {
  state.previewSeq += 1;
  state.pendingLiveCase = null;
  apiPost("/api/batch/preview-cancel", {}, 5000)
    .then((r) => {
      if (r && typeof r.preview_token === "number") {
        state.serverPreviewToken = Math.max(state.serverPreviewToken, r.preview_token);
      }
    })
    .catch(() => {});
}

async function previewBatchCase(cItem, silent = false, opts = {}) {
  if (!cItem || !cItem.path) return;
  const isAutoLive = !!opts.isAutoLive;
  const want3d = opts.render3d !== undefined ? !!opts.render3d : true;
  if (state.activeRunKind === "single") {
    if (!isAutoLive && !silent) {
      toast("当前正在执行单病例分割，请等待完成或点击「取消」后再切换预览病例。", true);
    }
    return;
  }
  if (!isAutoLive && state.activeRunKind === "batch") {
    state.livePreviewPaused = true;
    state.pendingLiveCase = null;
    updateLivePreviewPill();
  }
  const capturedBatchGen = state.batchGen;
  const seq = ++state.previewSeq;
  try {
    if (!silent) toast(`正在载入病例 ${cItem.id} 及其分割标签...`);
    const mid = (state.selectedModel && state.selectedModel.id) || "";
    const reqBody = {
      case_id: cItem.id,
      path: cItem.path,
      batch_out_dir: opts.batchOutDir || state.lastBatchOutDir || "",
      mask_path: opts.maskPath || "",
      image_only: !!opts.imageOnly,
      model_id: mid,
    };
    // Auto-live previews enforce server preview_token so delayed/cancelled auto-previews never commit;
    // explicit manual clicks omit min_token so a user click ALWAYS supersedes any in-flight auto-preview!
    if (isAutoLive) {
      reqBody.preview_token = state.serverPreviewToken;
    }
    const res = await apiPost("/api/batch/preview-case", reqBody, 25000);
    if (res && typeof res.preview_token === "number") {
      state.serverPreviewToken = Math.max(state.serverPreviewToken, res.preview_token);
    }
    if (seq !== state.previewSeq || capturedBatchGen !== state.batchGen) return;
    if (state.activeRunKind === "single") return;
    if (isAutoLive && (state.livePreviewPaused || getLivePreviewMode() === "off")) return;
    const effectiveWant3d = opts.imageOnly ? false : (isAutoLive ? (getLivePreviewMode() === "2d_3d") : want3d);
    state.activeBatchCaseId = cItem.id;
    applyLoadedImage(res.image, { preserveBatch: true, hasMask: res.has_mask, silent: true, defer3d: true, isDemo: false });
    if (opts.imageOnly) {
      document.getElementById("hud-voxel").textContent = `正在分割当前病例：${cItem.id}（完成后自动叠加 2D/3D 分割标签）`;
    }
    if (res.has_mask && res.mask) {
      state.completedBatchIds.add(cItem.id);
      state.currentMaskPath = res.mask_path || null;
      state.canDeleteMask = !!res.can_delete;
      renderOrgansAndStats(res.mask.legend, res.stats, res.biomarkers);
      setDisplayMode("overlay");
      if (Array.isArray(res.mask.focus_voxel) && res.mask.focus_voxel.length === 3) {
        viewer.jumpToVoxel(res.mask.focus_voxel[0], res.mask.focus_voxel[1], res.mask.focus_voxel[2]);
      } else {
        viewer.refreshAll();
      }
      if (effectiveWant3d) {
        viewer3d.refresh(false, true);
      } else {
        viewer3d.clearAll();
      }
      updateExportButtons({ output_dir: state.lastBatchOutDir || "" });
      if (!silent) toast(`已预览 ${cItem.id}（含 ${res.mask.labels_count} 个分割结构；如不满意可点击右侧「删此标签」或「重跑当前」）`);
    } else {
      state.currentMaskPath = null;
      state.canDeleteMask = false;
      viewer3d.clearAll();
      updateMaskActionButtons();
      if (!silent) toast(`已预览原影像 ${cItem.id}（尚未生成输出标签，可直接点击「重跑当前」或第 3 步批量分割）`);
    }
    renderBatchPanel();
    renderRightCaseBrowser();
    updateLivePreviewPill();
  } catch (e) {
    if (seq === state.previewSeq && !isAutoLive) toast(e.message, true);
  }
}

async function enqueueLiveBatchPreview(latestCase) {
  if (!latestCase || !latestCase.path || !latestCase.case_id) return;
  const mode = getLivePreviewMode();
  if (mode === "off" || state.livePreviewPaused) return;
  const mprActive = document.getElementById("mpr-shell")?.classList.contains("active") && currentViewName === "workspace";
  const capturedBatchGen = state.batchGen;
  if (!mprActive) {
    state.pendingLiveCase = { ...latestCase, _batchGen: capturedBatchGen };
    return;
  }
  if (state.livePreviewInFlight) {
    state.pendingLiveCase = { ...latestCase, _batchGen: capturedBatchGen };
    return;
  }
  // Clear any superseded queued case before starting an immediate live preview
  state.pendingLiveCase = null;
  state.livePreviewInFlight = true;
  try {
    await previewBatchCase(
      { id: latestCase.case_id, path: latestCase.path },
      true,
      {
        isAutoLive: true,
        render3d: latestCase.image_only ? false : (mode === "2d_3d"),
        imageOnly: !!latestCase.image_only,
        maskPath: latestCase.mask_path || "",
        batchOutDir: latestCase.batch_out_dir || state.lastBatchOutDir || "",
      },
    );
  } finally {
    state.livePreviewInFlight = false;
    if (
      state.pendingLiveCase
      && state.pendingLiveCase._batchGen === state.batchGen
      && !state.livePreviewPaused
      && getLivePreviewMode() !== "off"
    ) {
      const nextCase = state.pendingLiveCase;
      state.pendingLiveCase = null;
      enqueueLiveBatchPreview(nextCase);
    } else if (state.pendingLiveCase && state.pendingLiveCase._batchGen !== state.batchGen) {
      state.pendingLiveCase = null;
    }
  }
}

async function clearCurrentViewerDisplay(opts = {}) {
  const silent = !!opts.silent;
  const keepBatchInfo = opts.keepBatchInfo !== undefined ? !!opts.keepBatchInfo : true;
  if (state.activeRunKind === "single") {
    if (!silent) toast("当前正在执行单病例分割，请等待完成或点击「取消」后再清空展示。", true);
    return false;
  }
  state.previewSeq += 1;
  state.pendingLiveCase = null;
  try {
    const res = await apiPost("/api/viewer/clear", {});
    if (res && typeof res.preview_token === "number") {
      state.serverPreviewToken = Math.max(state.serverPreviewToken, res.preview_token);
    }
  } catch (e) {
    if (!silent) toast(e.message, true);
    return false;
  }
  state.isDemoLoaded = false;
  state.activeBatchCaseId = null;
  state.legend = [];
  state.stats = [];
  state.visibleLabels = null;
  state.currentMaskPath = null;
  state.canDeleteMask = false;
  state.sequences = [];
  state.activeSequence = "";
  viewer.visibleLabels = null;
  viewer3d.visibleLabels = null;
  viewer.clear();
  viewer3d.clearAll();
  const seqBar = document.getElementById("mri-seq-bar");
  if (seqBar) {
    seqBar.style.display = "none";
    seqBar.innerHTML = "";
  }
  const list = document.getElementById("organ-list");
  if (list) list.innerHTML = `<div style="color:var(--text-muted);font-size:12px;padding:12px;text-align:center;">已清空当前页面展示。导入影像或开始分割后，将自动跟随当前分割文件实时显示。</div>`;
  const pill = document.getElementById("organ-count-pill");
  if (pill) pill.textContent = "0 结构";
  const bioBox = document.getElementById("bio-box");
  if (bioBox) bioBox.textContent = "临床衍生指标将在完成分割后自动汇总（肺气肿指数 LAA-950%、肝脾密度差、双侧不对称率、椎体 HU）。";
  updateExportButtons({});
  if (!keepBatchInfo || !state.batchCases.length) {
    const infoEl = document.getElementById("loaded-info");
    if (infoEl) infoEl.textContent = "尚未导入影像。支持单个 NIfTI/NRRD/MHA/超声图像、DICOM 序列，或选择整个文件夹进入批量队列。";
    document.getElementById("step-1")?.classList.remove("done");
    document.getElementById("step-1")?.classList.add("active");
    const s1 = document.getElementById("step-num-1");
    if (s1) s1.textContent = "1";
  }
  if (!state.activeRunKind) {
    document.getElementById("step-3")?.classList.remove("done");
    const s3 = document.getElementById("step-num-3");
    if (s3) s3.textContent = "3";
    const segBar = document.getElementById("seg-progress");
    if (segBar) segBar.style.width = "0%";
    const segMsg = document.getElementById("seg-msg");
    if (segMsg) segMsg.textContent = "";
  }
  renderBatchPanel();
  updateMaskActionButtons();
  updateHomeWorkspaceButtons();
  if (!silent) toast("已清空当前页面展示！后续分割将自动跟随当前分割的文件实时显示。");
  return true;
}

async function handleClearCurrentMask() {
  state.previewSeq += 1;
  try {
    await apiPost("/api/mask/clear", {});
    resetMaskUI(true);
    toast("已清空当前图像的标签（保留原影像），可重新选模型并分割。");
  } catch (e) {
    toast(e.message, true);
  }
}

function showConfirmDialog({ title = "确认操作", body = "", fileLabel = "", note = "", confirmText = "确认删除", cancelText = "取消" } = {}) {
  return new Promise((resolve) => {
    const backdrop = document.getElementById("confirm-modal");
    const titleEl = document.getElementById("confirm-modal-title");
    const bodyEl = document.getElementById("confirm-modal-body");
    const fileEl = document.getElementById("confirm-modal-file");
    const noteEl = document.getElementById("confirm-modal-note");
    const btnOk = document.getElementById("btn-confirm-ok");
    const btnCancel = document.getElementById("btn-confirm-cancel");
    if (!backdrop || !btnOk || !btnCancel) {
      resolve(false);
      return;
    }
    if (titleEl) titleEl.textContent = title;
    if (bodyEl) bodyEl.textContent = body;
    if (fileEl) {
      fileEl.textContent = fileLabel;
      fileEl.style.display = fileLabel ? "block" : "none";
    }
    if (noteEl) {
      noteEl.textContent = note;
      noteEl.style.display = note ? "block" : "none";
    }
    btnOk.textContent = confirmText;
    btnCancel.textContent = cancelText;
    backdrop.style.display = "flex";
    btnCancel.focus();

    const cleanup = (ans) => {
      backdrop.style.display = "none";
      btnOk.removeEventListener("click", onOk);
      btnCancel.removeEventListener("click", onCancel);
      backdrop.removeEventListener("click", onBackdrop);
      window.removeEventListener("keydown", onKey, true);
      resolve(ans);
    };
    const onOk = () => cleanup(true);
    const onCancel = () => cleanup(false);
    const onBackdrop = (ev) => { if (ev.target === backdrop) cleanup(false); };
    const onKey = (ev) => {
      if (ev.key === "Escape") {
        ev.preventDefault();
        ev.stopPropagation();
        cleanup(false);
      }
    };
    btnOk.addEventListener("click", onOk);
    btnCancel.addEventListener("click", onCancel);
    backdrop.addEventListener("click", onBackdrop);
    window.addEventListener("keydown", onKey, true);
  });
}

async function handleDeleteCurrentMask() {
  if (!state.canDeleteMask || !state.currentMaskPath) {
    toast("仅支持删除 outputs 输出目录内生成的标签文件（内置示例与原影像受只读保护）。", true);
    return;
  }
  const fname = state.currentMaskPath.split(/[\\/]/).pop();
  const confirmed = await showConfirmDialog({
    title: "确认删除当前输出标签？",
    body: "删除后将从输出目录移除该标签文件，并将当前视图的叠加标签清零，随后可重新分割渲染。",
    fileLabel: `待删除标签：${fname}`,
    note: "✓ 原始医学影像只读保护，绝不会被修改或删除",
    confirmText: "确认删除标签",
    cancelText: "取消",
  });
  if (!confirmed) {
    return;
  }
  const seq = ++state.previewSeq;
  try {
    const delCaseId = state.activeBatchCaseId || "";
    const res = await apiPost("/api/mask/delete", {
      mask_path: state.currentMaskPath,
      case_id: delCaseId,
      batch_out_dir: state.lastBatchOutDir || "",
    });
    if (seq !== state.previewSeq) return;
    if (delCaseId) state.completedBatchIds.delete(delCaseId);
    if (res.cleared) resetMaskUI(true);
    renderBatchPanel();
    if (res.delete_errors && res.delete_errors.length) {
      toast(`部分清理失败：${res.delete_errors[0]}`, true);
    } else {
      toast(`已删除 ${res.deleted_files.length} 个输出标签项并清零当前图像标签，可直接点击「重跑当前」重新分割！`);
    }
  } catch (e) {
    if (seq === state.previewSeq) toast(e.message, true);
  }
}

async function handleResegmentCurrent() {
  if (!viewer.shape) {
    toast("请先导入影像或在批量列表中点击一个病例", true);
    return;
  }
  try {
    await apiPost("/api/mask/clear", {});
    resetMaskUI(true);
    await runSegmentation({ forceOverwrite: true });
  } catch (e) {
    toast(e.message, true);
  }
}

function renderSequenceBar(sequences, activeKey) {
  state.sequences = sequences || [];
  state.activeSequence = activeKey || "";
  const bar = document.getElementById("mri-seq-bar");
  if (!bar) return;
  bar.innerHTML = "";
  if (!state.sequences.length) {
    bar.style.display = "none";
    return;
  }
  bar.style.display = "inline-flex";
  state.sequences.forEach((s) => {
    const btn = document.createElement("button");
    btn.className = "theme-btn" + (s.key === state.activeSequence ? " active" : "");
    btn.textContent = s.label || s.key.toUpperCase();
    btn.title = `切换至 ${s.label || s.key} 序列（保持肿瘤标签对齐）`;
    btn.addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/demo/switch-sequence", { sequence: s.key });
        state.activeSequence = s.key;
        viewer.wl = res.image.wl_center;
        viewer.ww = res.image.wl_width;
        if (res.image.wl_presets) viewer.setWlPresets(res.image.wl_presets, res.image.wl_center, res.image.wl_width);
        viewer.volRev += 1;
        viewer.refreshAll();
        bar.querySelectorAll(".theme-btn").forEach((b) => b.classList.toggle("active", b === btn));
        toast(`已切换 MRI 序列：${res.label}`);
      } catch (e) { toast(e.message, true); }
    });
    bar.appendChild(btn);
  });
}

async function loadRealDemo(kind = "ct", demoId = "", title = "") {
  try {
    const labelTxt = title || kind.toUpperCase();
    toast(`正在载入 ${labelTxt} 示例...`);
    const payload = { kind };
    if (demoId) payload.demo_id = demoId;
    const res = await apiPost("/api/load-demo", payload);
    if (kind === "us" && !res.image) {
      switchView("models");
      const usChip = Array.from(document.querySelectorAll(".cat-chip")).find((c) => c.textContent.includes("超声"));
      if (usChip) usChip.click();
      toast(res.notice || "已切换至超声公开模型库");
      return;
    }
    const resolvedTitle = res.demo_title || labelTxt;
    applyLoadedImage(res.image, { isDemo: true });
    renderSequenceBar(res.sequences || [], res.active_sequence || "");
    renderOrgansAndStats(res.mask.legend, res.stats, res.biomarkers);
    updateExportButtons(res.outputs);
    if (res.label_only) {
      setDisplayMode("mask_only");
      document.getElementById("loaded-info").textContent = `${resolvedTitle}（脱敏标签；导入 NIfTI/DICOM 可切「仅影像 / 影像+标签」）· ${res.image.shape.join("×")}`;
    } else {
      setDisplayMode("overlay");
      document.getElementById("loaded-info").textContent = `${resolvedTitle} · ${res.image.shape.join("×")} (${res.image.modality})`;
    }
    viewer.refreshAll();
    viewer3d.refresh(false, true);
    document.getElementById("seg-progress").style.width = "100%";
    document.getElementById("seg-msg").textContent = `已加载 ${resolvedTitle}（${res.mask.labels_count} 个结构 · Radiology 3D 交互建模）`;
    document.getElementById("step-3").classList.add("done");
    document.getElementById("step-num-3").textContent = "✓";
    toast(`${resolvedTitle} 已就绪！双击任意视口放大，右侧勾选器官可实时同步 2D/3D 显隐与透明度。`);
  } catch (e) {
    toast(e.message, true);
  }
}

function resetSingleSegControls(errMsg = "") {
  if (state.pollTimer) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
  state.activeRunKind = null;
  document.getElementById("btn-run-seg").disabled = false;
  document.getElementById("btn-cancel-seg").disabled = true;
  if (errMsg) {
    document.getElementById("seg-progress").style.width = "0%";
    const msgEl = document.getElementById("seg-msg");
    if (msgEl) {
      msgEl.style.color = "#f85149";
      msgEl.textContent = errMsg;
    }
  }
  updateHomeWorkspaceButtons();
  updateLivePreviewPill();
}

async function runSegmentation(opts = {}) {
  if (state.activeRunKind) {
    toast("已有分割任务正在执行中，请等待完成或先点击「取消」。", true);
    return;
  }
  if (!viewer.shape) {
    toast("请先导入 NIfTI / DICOM 影像或载入真实案例", true);
    return;
  }
  const m = state.selectedModel || state.models[0];
  if (!m) return;
  invalidateServerPreviews();
  const runGen = ++state.singleRunGen;
  const runCaseId = state.activeBatchCaseId || "";
  state.activeRunKind = "single";
  document.getElementById("btn-run-seg").disabled = true;
  document.getElementById("btn-cancel-seg").disabled = false;
  document.getElementById("seg-progress").style.width = "5%";
  const msgEl = document.getElementById("seg-msg");
  msgEl.style.color = "";
  msgEl.textContent = "正在启动隔离推理...";
  const openBatchBtn = document.getElementById("btn-open-batch-out");
  if (openBatchBtn) openBatchBtn.style.display = "none";

  try {
    const queue = state.modelQueue.length ? state.modelQueue : [m];
    const modelsPayload = queue.map((item) => {
      const roiSubset = getSelectedSubLabels(item.id);
      return {
        id: item.id,
        engine: item.engine,
        task: item.task,
        roi_subset: roiSubset,
        params: {
          fast: (item.id === "ts_total" || item.id === "ts_total_mr") ? Boolean(document.getElementById("chk-fast")?.checked) : false,
          fastest: false,
          ...(roiSubset.length ? { roi_subset: roiSubset } : {}),
        },
      };
    });
    const labelMode = (document.getElementById("sel-label-mode") && document.getElementById("sel-label-mode").value) || "single_nifti";
    const namingStyle = (document.getElementById("sel-naming-style") && document.getElementById("sel-naming-style").value) || "nnunet";
    const mergeStrategy = (document.getElementById("sel-merge-strategy") && document.getElementById("sel-merge-strategy").value) || "union";
    const customOutDir = (document.getElementById("inp-output-dir") && document.getElementById("inp-output-dir").value.trim()) || "";
    const skipExisting = opts.forceOverwrite ? false : (document.getElementById("chk-skip-existing") ? document.getElementById("chk-skip-existing").checked : true);
    const autoDownload = document.getElementById("chk-auto-download") ? document.getElementById("chk-auto-download").checked : true;
    const cleanMode = document.getElementById("chk-clean-mode") ? document.getElementById("chk-clean-mode").checked : true;
    await apiPost("/api/segment/start", {
      engine: m.engine,
      task: m.task,
      params: modelsPayload[0].params,
      models: modelsPayload,
      label_output_mode: labelMode,
      naming_style: namingStyle,
      merge_strategy: mergeStrategy,
      output_dir: customOutDir,
      existing_policy: skipExisting ? "skip" : "overwrite",
      auto_download: autoDownload,
      privacy_deidentify: document.getElementById("chk-deid").checked,
      clean_mode: cleanMode,
      export_meshes: cleanMode ? false : document.getElementById("chk-mesh").checked,
    });
    if (runGen !== state.singleRunGen) return;
    pollSegStatus(runGen, runCaseId);
  } catch (e) {
    if (runGen === state.singleRunGen) {
      resetSingleSegControls(`启动失败：${e.message || "未知错误"}`);
      toast(e.message, true);
    }
  }
}

function pollSegStatus(runGen, runCaseId = "") {
  if (state.pollTimer) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
  let consecutiveErrors = 0;
  const scheduleNext = () => {
    if (runGen !== state.singleRunGen || state.activeRunKind !== "single") return;
    state.pollTimer = setTimeout(tick, 800);
  };
  const tick = async () => {
    if (runGen !== state.singleRunGen || state.activeRunKind !== "single") return;
    try {
      const resp = await apiGet("/api/segment/status");
      if (runGen !== state.singleRunGen) return;
      const job = resp && typeof resp === "object" ? resp.job : null;
      if (!job || typeof job !== "object") {
        throw new Error("无效的分割状态响应");
      }
      consecutiveErrors = 0;
      document.getElementById("seg-progress").style.width = `${job.progress || 0}%`;
      const msgEl = document.getElementById("seg-msg");
      msgEl.style.color = job.state === "failed" ? "#f85149" : "";
      msgEl.textContent = job.message || "";
      if (job.state === "completed") {
        resetSingleSegControls();
        document.getElementById("step-3").classList.add("done");
        document.getElementById("step-num-3").textContent = "✓";
        if (job.mask && (runCaseId === "" || state.activeBatchCaseId === runCaseId)) {
          state.currentMaskPath = job.mask.mask_path || (job.outputs && job.outputs.deidentified_mask_path) || null;
          state.canDeleteMask = !!state.currentMaskPath;
          renderOrgansAndStats(job.mask.legend, job.stats, job.biomarkers);
          setDisplayMode("overlay");
          viewer.refreshAll();
          viewer3d.refresh(false, true);
        }
        updateExportButtons(job.outputs);
        refreshCases();
        toast(job.message || "分割完成！");
        return;
      }
      if (job.state === "failed" || job.state === "cancelled") {
        resetSingleSegControls();
        toast(job.message || "分割失败", true);
        return;
      }
      scheduleNext();
    } catch (err) {
      if (runGen !== state.singleRunGen) return;
      consecutiveErrors += 1;
      if (consecutiveErrors >= 10) {
        resetSingleSegControls("状态轮询连续失败，已释放控制锁，请检查本地服务后重试。");
        toast("状态轮询中断，已解锁按钮。", true);
        return;
      }
      scheduleNext();
    }
  };
  scheduleNext();
}

async function refreshCases() {
  try {
    const { cases } = await apiGet("/api/cases");
    const tbody = document.getElementById("cases-tbody");
    tbody.innerHTML = "";
    if (!cases.length) {
      tbody.innerHTML = `<tr><td colspan="6" style="color:var(--text-muted);text-align:center;">暂无病例记录</td></tr>`;
      return;
    }
    cases.forEach((c) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${(c.created_at || "").slice(0, 16).replace("T", " ")}</td>
        <td>${c.input_name || "-"}</td>
        <td>${c.modality || "CT"}</td>
        <td>${c.engine}/${c.task}</td>
        <td>${c.num_structures || 0}</td>
        <td>
          <button class="btn btn-sm" data-load="${c.case_id}">载入</button>
          <button class="btn btn-sm btn-danger" data-del="${c.case_id}">删除</button>
        </td>`;
      tr.querySelector("[data-load]").addEventListener("click", async () => {
        const res = await apiPost("/api/cases/load", { case_id: c.case_id });
        if (res.image) applyLoadedImage(res.image);
        if (res.mask) renderOrgansAndStats(res.mask.legend, res.stats, res.biomarkers);
        updateExportButtons({ output_dir: c.output_dir, excel_path: c.excel_path, html_report_path: c.html_report_path });
        switchView("workspace");
      });
      tr.querySelector("[data-del]").addEventListener("click", async () => {
        await apiPost("/api/cases/delete", { case_id: c.case_id });
        refreshCases();
      });
      tbody.appendChild(tr);
    });
  } catch {}
}

function updateRuntimeBadge(cfg, docker, hw) {
  const badge = document.getElementById("badge-runtime");
  const mode = cfg.execution_mode || "docker";
  const gpuTxt = hw && hw.gpus && hw.gpus.length ? hw.gpus[0].name.replace("NVIDIA GeForce ", "") : "CPU";
  if (mode === "docker") {
    if (docker && docker.daemon_running) {
      badge.className = "pill docker-on";
      badge.textContent = `Docker 就绪 · ${gpuTxt}`;
    } else if (docker && docker.local_fallback_ready) {
      badge.className = "pill docker-on";
      badge.textContent = `本机 GPU 就绪 · ${gpuTxt}`;
      badge.title = "Docker 未启动，已自动启用本机 GPU/Python 推理回退";
    } else {
      badge.className = "pill docker-off";
      badge.textContent = `Docker 未启动 · ${gpuTxt}`;
    }
  } else {
    badge.className = "pill docker-on";
    badge.textContent = `本地GPU模式 · ${gpuTxt}`;
  }
  const dbox = document.getElementById("docker-status-box");
  if (dbox && docker) {
    dbox.innerHTML = `<b>模式：</b>${mode}<br/><b>Docker：</b>${docker.daemon_running ? "运行中 v" + docker.server_version : "未启动/未安装"}<br/><b>指引：</b>${docker.guidance || ""}`;
  }
}

async function handleNativeDrop(paths) {
  const overlay = document.getElementById("native-drop-overlay");
  if (overlay) overlay.style.display = "none";
  if (!Array.isArray(paths) || !paths.length) return;
  if (currentViewName === "gallery") {
    await gallery3d.handleDroppedPaths(paths, { append: true });
    return;
  }
  if (state.activeRunKind === "batch" || state.activeRunKind === "single") {
    toast("当前正在执行分割任务，请等待完成或先点击「取消」后再拖入新影像。", true);
    return;
  }
  const myImportGen = ++state.importGen;
  try {
    toast("正在识别拖入的医学影像或文件夹...");
    const res = await apiPost("/api/inspect-drop", { paths, recursive: isScanRecursive() }, 20000);
    if (myImportGen !== state.importGen || state.activeRunKind) return;
    switchView("workspace");
    syncHomeSelectionToQueue();
    if (res.action === "single_file" || res.action === "dicom_dir") {
      invalidateServerPreviews();
      state.batchGen += 1;
      await handleLoadPath(res.path);
      return;
    }
    if (res.action === "batch_folder") {
      await handleLoadFolder(res.folder, { importGen: myImportGen });
      return;
    }
    if (res.action === "multi_files" && Array.isArray(res.cases) && res.cases.length) {
      // Auto-pair dropped images + labels into the session Right-Side Case Browser (supports pure browsing without running segmentation!)
      try {
        const pairRes = await apiPost("/api/browse/scan-pairs", { paths, recursive: isScanRecursive() }, 20000);
        if (myImportGen !== state.importGen || state.activeRunKind) return;
        if (pairRes && Array.isArray(pairRes.cases) && pairRes.cases.length) {
          applyBrowseScanResult(pairRes, { autoPreviewFirst: true });
          return;
        }
      } catch (_) {}
      invalidateServerPreviews();
      state.batchGen += 1;
      state.lastBatchFolder = "";
      state.lastBatchOutDir = null;
      state.batchCases = res.cases;
      state.completedBatchIds = new Set();
      state.skippedBatchIds = new Set();
      state.activeBatchCaseId = null;
      renderBatchPanel();
      showWorkspaceMPR();
      const truncNote = res.truncated ? "（部分超限已截断）" : "";
      document.getElementById("loaded-info").textContent = `批量模式（拖入多文件）：已载入 ${state.batchCases.length} 例${truncNote}（源只读）`;
      document.getElementById("step-1").classList.add("done");
      document.getElementById("step-num-1").textContent = "✓";
      document.getElementById("step-3").classList.add("active");
      toast(`已直接载入拖入的 ${state.batchCases.length} 个影像病例${truncNote}！可直接点击第 3 步「开始批量分割」或点击列表查看。`);
      return;
    }
    toast("未在拖入内容中识别到支持的医学影像。", true);
  } catch (e) {
    if (myImportGen === state.importGen) toast(e.message || "拖入加载失败", true);
  }
}

async function bootstrap() {
  await initBridge();
  const hideDropOverlay = () => {
    const ov = document.getElementById("native-drop-overlay");
    if (ov) ov.style.display = "none";
  };
  window.addEventListener("dragover", (e) => { e.preventDefault(); }, false);
  window.addEventListener("drop", (e) => { e.preventDefault(); hideDropOverlay(); }, false);
  window.addEventListener("blur", hideDropOverlay, false);
  window.__onNativeDragState = (active) => {
    const ov = document.getElementById("native-drop-overlay");
    if (ov) ov.style.display = active ? "flex" : "none";
  };
  window.__onNativeDrop = (paths) => { handleNativeDrop(paths); };

  const data = await apiGet("/api/bootstrap");
  if (typeof data.preview_token === "number") {
    state.serverPreviewToken = Math.max(state.serverPreviewToken, data.preview_token);
  }
  state.config = data.config;
  state.models = data.models || [];
  modelHub.setData(data.categories, state.models);
  updateRuntimeBadge(data.config, data.docker, data.hardware);

  // Restore last saved session (folder, output dir, checked models/sub-labels, Step 3 toggles)
  const sess = data.session || {};
  state.sessionSeq = Math.max(0, Number(sess.session_seq || 0));
  state.sessionRestoring = true;
  try {
    if (sess.theme) applyTheme(sess.theme);
    if (sess.palette_id || (sess.custom_label_colors && Object.keys(sess.custom_label_colors).length)) {
      applyPaletteSync(sess.palette_id || DEFAULT_PALETTE_ID, sess.custom_label_colors || {}, false, true);
    }
    if (sess.bg_3d_color) {
      apply3DBackground(sess.bg_3d_color, true);
    }
    const setChk = (id, key) => {
      const el = document.getElementById(id);
      if (el && typeof sess[key] === "boolean") el.checked = sess[key];
    };
    const setVal = (id, key) => {
      const el = document.getElementById(id);
      if (el && typeof sess[key] === "string" && sess[key]) el.value = sess[key];
    };
    // Always default to top-level-only scan on launch (never auto-enable recursive subfolder scan!)
    const scopeSel = document.getElementById("sel-scan-scope");
    if (scopeSel) scopeSel.value = "top_only";
    setChk("chk-clean-mode", "clean_mode");
    setChk("chk-skip-existing", "skip_existing");
    setChk("chk-auto-download", "auto_download");
    setChk("chk-deid", "deidentify");
    setVal("inp-output-dir", "output_dir");
    setVal("sel-label-mode", "label_mode");
    setVal("sel-naming-style", "naming_style");
    setVal("sel-merge-strategy", "merge_strategy");
    setVal("sel-live-preview", "live_preview_mode");
    const chkCleanEl = document.getElementById("chk-clean-mode");
    const chkMeshEl = document.getElementById("chk-mesh");
    if (chkCleanEl && chkMeshEl) {
      chkMeshEl.disabled = !!chkCleanEl.checked;
      if (chkCleanEl.checked) chkMeshEl.checked = false;
    }

    // Restore checked sub-labels & models
    selectedSubLabelsMap.clear();
    if (sess.selected_sublabels && typeof sess.selected_sublabels === "object") {
      Object.entries(sess.selected_sublabels).forEach(([mid, keys]) => {
        if (Array.isArray(keys) && keys.length) {
          selectedSubLabelsMap.set(String(mid), new Set(keys.map(String)));
        }
      });
    }
    homeSelectedIds.clear();
    const restoredModels = [];
    const legacyAliases = {
      ts_total_v3: "ts_total",
      ts_total_fast: "ts_total",
      ts_total_fastest: "ts_total",
      ts_total_v3_fast: "ts_total",
      ts_total_mr_fast: "ts_total_mr",
      ts_body_6mm: "ts_body",
    };
    const legacyFastIds = new Set(["ts_total_fast", "ts_total_v3_fast", "ts_total_mr_fast", "ts_total_fastest", "ts_body_6mm"]);
    const legacy6mmIds = new Set(["ts_total_fastest", "ts_body_6mm"]);
    let migratedFast = false;
    let migratedRetired6mm = false;
    if (Array.isArray(sess.selected_model_ids)) {
      sess.selected_model_ids.forEach((rawMid) => {
        if (legacyFastIds.has(rawMid)) migratedFast = true;
        if (legacy6mmIds.has(rawMid)) migratedRetired6mm = true;
        const mid = legacyAliases[rawMid] || rawMid;
        const found = state.models.find((x) => x.id === mid);
        if (found && !homeSelectedIds.has(found.id)) {
          homeSelectedIds.add(found.id);
          restoredModels.push(found);
        }
      });
    }

    // Populate interactive 3-modality Home target chips (with restored checks!)
    renderHomeModalityTargets();

    if (restoredModels.length) {
      state.modelQueue = restoredModels;
      selectModel(restoredModels[0]);
      renderQueueChips();
      if (migratedFast) {
        const chkF = document.getElementById("chk-fast");
        if (chkF && !chkF.disabled) chkF.checked = true;
        if (migratedRetired6mm) {
          toast("原 6mm 版本已合并升级至 TotalSegmentator v3，已为您自动开启 3mm 快速模式");
        }
      }
    } else {
      const preferred = state.models.find((m) => m.id === "ts_total" && m.installed) || state.models.find((m) => m.installed) || state.models.find((m) => m.id === "ts_total_fast") || state.models[0];
      if (preferred) selectModel(preferred);
    }
  } finally {
    state.sessionRestoring = false;
  }

  // Auto-reload last batch image folder seamlessly after session restore!
  if (sess.last_batch_folder && sess.last_batch_folder_exists !== false) {
    await handleLoadFolder(sess.last_batch_folder, { silentRestore: true });
  }
  // If a backend batch is already running (e.g. after accidental page reload), re-attach seamlessly!
  try {
    const bRes = await apiGet("/api/batch/status");
    if (bRes && bRes.batch && bRes.batch.state === "running") {
      state.activeRunKind = "batch";
      state.lastBatchOutDir = bRes.batch.out_dir || state.lastBatchOutDir;
      state.lastBatchSnapshot = bRes.batch;
      document.getElementById("btn-run-seg").disabled = true;
      document.getElementById("btn-cancel-seg").disabled = false;
      showWorkspaceMPR();
      pollBatchStatus();
    }
  } catch {}
  updateHomeWorkspaceButtons();

  const verEl = document.getElementById("brand-version");
  if (verEl && data.config && data.config.version) {
    verEl.textContent = `v${data.config.version}`;
  }
  document.getElementById("set-exec-mode").value = data.config.execution_mode || "docker";
  const mirEl = document.getElementById("set-mirror-prefix");
  if (mirEl) mirEl.value = data.config.mirror_prefix || "";
  const regEl = document.getElementById("set-registry-url");
  if (regEl) regEl.value = data.config.registry_url || "";
  document.getElementById("set-shortcut-mode").value = (data.config.launcher && data.config.launcher.selected_mode) || "standalone_exe";
  if (data.shortcut) {
    document.getElementById("shortcut-status-box").innerHTML = data.shortcut.exists
      ? `<b>状态：</b>已存在<br/><b>文件：</b>${data.shortcut.shortcut_path}<br/><b>目标：</b>${data.shortcut.target || ""} ${data.shortcut.arguments || ""}`
      : `<b>状态：</b>尚未创建桌面快捷方式`;
  }
  refreshCases();
  // Quietly check for new desktop app releases 2.5s after startup (non-blocking, offline-safe)
  setTimeout(() => { checkAppUpdates(false, { silent: true }); }, 2500);
}

// Theme switcher (Darcula default / GitHub Dark / GitHub Light)
let savedTheme = "darcula";
try { savedTheme = localStorage.getItem("medseg_theme") || "darcula"; } catch {}
applyTheme(savedTheme);
document.querySelectorAll("[data-theme-set]").forEach((btn) => {
  btn.addEventListener("click", () => { applyTheme(btn.dataset.themeSet); scheduleSessionSave(); });
});
const setThemeSel = document.getElementById("set-theme");
if (setThemeSel) setThemeSel.addEventListener("change", (e) => { applyTheme(e.target.value); scheduleSessionSave(); });

// Wire UI Events
document.querySelectorAll(".nav-btn").forEach((b) =>
  b.addEventListener("click", () => {
    const targetView = b.dataset.view;
    switchView(targetView);
    if (targetView === "workspace") {
      const welcomeVisible = document.getElementById("welcome-screen")?.style.display !== "none";
      if (welcomeVisible && (state.activeRunKind || state.batchCases.length > 0 || viewer.shape)) {
        enterWorkspaceDirect();
      }
    }
  }),
);
const livePreviewPill = document.getElementById("live-preview-pill");
if (livePreviewPill) {
  livePreviewPill.addEventListener("click", () => {
    const sel = document.getElementById("sel-live-preview");
    if (getLivePreviewMode() === "off") {
      if (sel) sel.value = "2d_3d";
      state.livePreviewPaused = false;
      scheduleSessionSave();
      updateLivePreviewPill();
      if (state.lastBatchSnapshot?.latest_completed_case) {
        enqueueLiveBatchPreview(state.lastBatchSnapshot.latest_completed_case);
      }
      toast("已开启实时 2D+3D 预览，将在每例推理完成后自动刷新！");
    } else if (state.livePreviewPaused) {
      state.livePreviewPaused = false;
      updateLivePreviewPill();
      if (state.lastBatchSnapshot?.latest_completed_case) {
        enqueueLiveBatchPreview(state.lastBatchSnapshot.latest_completed_case);
      }
      toast("已恢复实时跟随最新完成病例！");
    } else {
      state.livePreviewPaused = true;
      invalidateServerPreviews();
      updateLivePreviewPill();
      toast("已暂停实时自动切换，当前可自由查看任意已生成病例（再点绿色标签可恢复）");
    }
  });
}
document.getElementById("btn-open-hub").addEventListener("click", () => switchView("models"));
document.getElementById("btn-pick-nifti").addEventListener("click", async () => handleLoadPath(await pickImageFile()));
document.getElementById("btn-welcome-nifti").addEventListener("click", async () => handleLoadPath(await pickImageFile()));
document.getElementById("btn-pick-dicom").addEventListener("click", async () => handleLoadPath(await pickDicomDir()));
document.getElementById("btn-welcome-dicom").addEventListener("click", async () => handleLoadPath(await pickDicomDir()));
const btnPickFolder = document.getElementById("btn-pick-folder");
if (btnPickFolder) btnPickFolder.addEventListener("click", async () => handleLoadFolder(await pickBatchFolder()));
const btnPickMask = document.getElementById("btn-pick-mask");
if (btnPickMask) btnPickMask.addEventListener("click", async () => handleLoadMaskFile(await pickMaskFile()));
const btnWelcomeFolder = document.getElementById("btn-welcome-folder");
if (btnWelcomeFolder) btnWelcomeFolder.addEventListener("click", async () => handleLoadFolder(await pickBatchFolder()));
const btnClearMask = document.getElementById("btn-clear-mask");
if (btnClearMask) btnClearMask.addEventListener("click", handleClearCurrentMask);
const btnDeleteMask = document.getElementById("btn-delete-mask");
if (btnDeleteMask) btnDeleteMask.addEventListener("click", handleDeleteCurrentMask);
const chkCleanMode = document.getElementById("chk-clean-mode");
const chkMesh = document.getElementById("chk-mesh");
if (chkCleanMode && chkMesh) {
  const _syncCleanMesh = () => {
    if (chkCleanMode.checked) {
      chkMesh.checked = false;
      chkMesh.disabled = true;
    } else {
      chkMesh.disabled = false;
    }
  };
  chkCleanMode.addEventListener("change", _syncCleanMesh);
  _syncCleanMesh();
}
const btnResegCurrent = document.getElementById("btn-reseg-current");
if (btnResegCurrent) btnResegCurrent.addEventListener("click", handleResegmentCurrent);
const btnBatchClear = document.getElementById("btn-batch-clear");
if (btnBatchClear) btnBatchClear.addEventListener("click", () => {
  if (state.activeRunKind === "batch") {
    toast("批量分割正在运行，请先点击「取消」再清空队列", true);
    return;
  }
  state.batchCases = [];
  state.lastBatchFolder = "";
  state.activeBatchCaseId = null;
  renderBatchPanel();
  scheduleSessionSave(true);
  if (!viewer.shape) {
    document.getElementById("loaded-info").textContent = "已清空批量队列。请选择单文件、DICOM 序列或文件夹。";
  }
});
const btnOpenBatchOut = document.getElementById("btn-open-batch-out");
if (btnOpenBatchOut) btnOpenBatchOut.addEventListener("click", () => openFolder(state.lastBatchOutDir));
const btnHubDlAll = document.getElementById("btn-hub-download-all");
if (btnHubDlAll) btnHubDlAll.addEventListener("click", startDownloadAllModels);
const btnHubDlCancel = document.getElementById("btn-hub-dl-cancel");
if (btnHubDlCancel) btnHubDlCancel.addEventListener("click", () => apiPost("/api/models/download-all/cancel"));

async function startDownloadAllModels() {
  const wrap = document.getElementById("hub-dl-all-wrap");
  const msg = document.getElementById("hub-dl-all-msg");
  const bar = document.getElementById("hub-dl-all-bar");
  if (wrap) wrap.style.display = "block";
  if (msg) msg.textContent = "正在启动全量公开权重下载与更新...";
  if (bar) bar.style.width = "3%";
  try {
    await apiPost("/api/models/download-all", {});
    clearInterval(state.dlAllPollTimer);
    state.dlAllPollTimer = setInterval(async () => {
      try {
        const { download_all: d } = await apiGet("/api/models/download-all/status");
        if (bar) bar.style.width = `${d.progress || 0}%`;
        if (msg) msg.textContent = d.message || "";
        if (["completed", "failed", "cancelled"].includes(d.state)) {
          clearInterval(state.dlAllPollTimer);
          await reloadModelsAndCatalog();
          toast(d.message || "全量权重更新完成", d.state === "failed");
        }
      } catch {}
    }, 1000);
  } catch (e) {
    toast(e.message, true);
  }
}
document.getElementById("btn-rail-demo").addEventListener("click", () => loadRealDemo("ct"));
document.getElementById("btn-welcome-demo").addEventListener("click", () => loadRealDemo("ct"));
const btnMri = document.getElementById("btn-welcome-demo-mri");
if (btnMri) btnMri.addEventListener("click", () => loadRealDemo("mri"));
const btnUs = document.getElementById("btn-welcome-demo-us");
if (btnUs) btnUs.addEventListener("click", () => loadRealDemo("us"));
const btnHelp = document.getElementById("btn-shortcuts-help");
if (btnHelp) btnHelp.addEventListener("click", () => toast("快捷键：1–5 窗宽窗位 · W 调窗 · Z 缩放 · P 平移 · X 十字 · 右键滑动调窗 · Ctrl+滚轮缩放 · R 复位视角 · T 透明掩膜 · C 十字线 · M MIP · Ctrl+Enter 开始分割"));

// Keyboard shortcuts for clinical workflow efficiency
window.addEventListener("keydown", (e) => {
  const tag = (e.target && e.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") return;
  if (e.ctrlKey && e.key === "Enter") { e.preventDefault(); triggerUnifiedSegmentation(); return; }
  const k = e.key.toLowerCase();
  if (["1", "2", "3", "4", "5"].includes(k)) {
    const chips = document.querySelectorAll(".wl-chip[data-wl]");
    const c = chips[Number(k) - 1];
    if (c) c.click();
  } else if (k === "w") {
    viewer.setToolMode("wl");
    viewer3d.setMagnifierMode(false);
  } else if (k === "z") {
    viewer.setToolMode("zoom");
    viewer3d.setMagnifierMode(false);
  } else if (k === "p") {
    viewer.setToolMode("pan");
    viewer3d.setMagnifierMode(false);
  } else if (k === "x") {
    viewer.setToolMode("crosshair");
    viewer3d.setMagnifierMode(false);
  } else if (k === "g") {
    viewer.setToolMode("magnifier");
    viewer3d.setMagnifierMode(true);
  } else if (k === "+" || k === "=") {
    viewer.setZoom(viewer.zoom * 1.15);
  } else if (k === "-") {
    viewer.setZoom(viewer.zoom / 1.15);
  } else if (k === "t") {
    document.getElementById("btn-toggle-transparent").click();
  } else if (k === "c") {
    document.getElementById("btn-toggle-crosshair").click();
  } else if (k === "d") {
    document.getElementById("btn-toggle-drawer").click();
  } else if (k === "m") {
    document.getElementById("btn-3d-mip").click();
  } else if (k === "escape") {
    restoreMaximizedViewport();
  } else if (k === "r") {
    viewer.resetView(true);
    viewer3d.clearMagnifier();
    if (viewer3d.controls) viewer3d.controls.target.set(0, 0, 0);
    viewer3d.setCameraAngles(22, 8); viewer3d.refresh(false);
    toast("已复位 2D 缩放/平移/默认窗宽窗位及 3D 视角");
  } else if (k === "[" || k === "]") {
    const s = document.getElementById("alpha-slider");
    const nv = Math.max(0, Math.min(100, Number(s.value) + (k === "]" ? 10 : -10)));
    s.value = String(nv);
    s.dispatchEvent(new Event("input"));
  }
});
function triggerUnifiedSegmentation() {
  if (state.batchCases.length > 0) {
    return runBatchSegmentation();
  }
  return runSegmentation();
}

document.getElementById("btn-run-seg").addEventListener("click", triggerUnifiedSegmentation);
document.getElementById("btn-cancel-seg").addEventListener("click", () => {
  if (state.activeRunKind === "batch") {
    return apiPost("/api/batch/cancel");
  }
  return apiPost("/api/segment/cancel");
});

// Drag & Drop (browser fallback)
const dz = document.getElementById("drop-zone");
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("dragover"); if (e.dataTransfer.files.length) toast("请通过「选择 NIfTI/DICOM」或原生窗口拖入文件"); });

// Window / Level chips
document.querySelectorAll(".wl-chip[data-wl]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".wl-chip[data-wl]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    viewer.setWindowLevel(Number(btn.dataset.wl), Number(btn.dataset.ww), { keepPreset: true });
  });
});

// Mouse tool mode buttons (Crosshair / WW-WL drag / Zoom drag / Pan drag / ROI Magnifier)
document.querySelectorAll("[data-mpr-tool]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.mprTool;
    viewer.setToolMode(mode);
    viewer3d.setMagnifierMode(mode === "magnifier");
  });
});

document.getElementById("btn-3d-pan")?.addEventListener("click", () => {
  const on = viewer3d.togglePanMode();
  toast(on ? "3D 移动模式已开启：左键拖动移动 3D 模型，右键旋转" : "3D 旋转模式：左键旋转，右键拖动移动 3D 模型");
});

// Direct WW / WL numeric inputs
const inpWw = document.getElementById("inp-ww");
const inpWl = document.getElementById("inp-wl");
const applyWlFromInputs = () => {
  const wwStr = inpWw ? inpWw.value.trim() : "";
  const wlStr = inpWl ? inpWl.value.trim() : "";
  const ww = wwStr !== "" ? Number(wwStr) : NaN;
  const wl = wlStr !== "" ? Number(wlStr) : NaN;
  if (Number.isFinite(ww) && ww > 0 && Number.isFinite(wl)) {
    viewer.setWindowLevel(wl, ww);
  } else {
    viewer.syncWlInputs();
  }
};
if (inpWw) {
  inpWw.addEventListener("change", applyWlFromInputs);
  inpWw.addEventListener("keydown", (e) => { if (e.key === "Enter") applyWlFromInputs(); });
}
if (inpWl) {
  inpWl.addEventListener("change", applyWlFromInputs);
  inpWl.addEventListener("keydown", (e) => { if (e.key === "Enter") applyWlFromInputs(); });
}

// 2D Zoom slider & Reset View button
const zoomSlider = document.getElementById("zoom-slider");
if (zoomSlider) {
  zoomSlider.addEventListener("input", (e) => {
    const pct = Number(e.target.value) || 100;
    viewer.setZoom(pct / 100);
  });
}
const btnViewReset = document.getElementById("btn-view-reset");
if (btnViewReset) {
  btnViewReset.addEventListener("click", () => {
    viewer.resetView(true);
    viewer3d.clearMagnifier();
    if (viewer3d.controls) viewer3d.controls.target.set(0, 0, 0);
    viewer3d.setCameraAngles(22, 8);
    viewer3d.refresh(false);
    toast("已复位 2D 缩放/平移/默认窗宽窗位及 3D 视角");
  });
}
const btnClearViewer = document.getElementById("btn-clear-viewer");
if (btnClearViewer) {
  btnClearViewer.addEventListener("click", () => {
    clearCurrentViewerDisplay({ keepBatchInfo: true });
  });
}

document.getElementById("alpha-slider").addEventListener("input", (e) => {
  const v = Number(e.target.value);
  document.getElementById("alpha-val").textContent = `${v}%`;
  viewer.alpha = v / 100;
  viewer.refreshAll();
  const sync3d = document.getElementById("chk-sync-alpha-3d");
  if (sync3d && sync3d.checked) {
    viewer3d.setOpacityScale(Math.max(0.05, v / 100));
  }
});

// Workspace Viewport Layout Switcher: Quad (AX/CO/SA + 3D) or Dual (AX+3D / CO+3D / SA+3D)
function setWorkspaceLayout(layout, persist = true) {
  const valid = ["quad", "dual_axial", "dual_coronal", "dual_sagittal"];
  const next = valid.includes(layout) ? layout : "quad";
  const grid = document.getElementById("quad-grid");
  if (grid) {
    restoreMaximizedViewport();
    grid.classList.remove("layout-dual-axial", "layout-dual-coronal", "layout-dual-sagittal");
    if (next === "dual_axial") grid.classList.add("layout-dual-axial");
    else if (next === "dual_coronal") grid.classList.add("layout-dual-coronal");
    else if (next === "dual_sagittal") grid.classList.add("layout-dual-sagittal");
  }
  document.querySelectorAll("[data-ws-layout]").forEach((b) => {
    b.classList.toggle("active", b.dataset.wsLayout === next);
  });
  if (persist) {
    try { localStorage.setItem("medseg_ws_layout", next); } catch (_) {}
  }
  requestAnimationFrame(() => {
    viewer3d.syncViewportSize();
    viewer.applyTransforms();
  });
}

document.querySelectorAll("[data-ws-layout]").forEach((btn) => {
  btn.addEventListener("click", () => setWorkspaceLayout(btn.dataset.wsLayout, true));
});
try {
  const savedWsLayout = localStorage.getItem("medseg_ws_layout");
  if (savedWsLayout && savedWsLayout !== "quad") setWorkspaceLayout(savedWsLayout, false);
} catch (_) {}

// Double-click any of the 4 viewports (Axial / Coronal / Sagittal / 3D) to maximize / restore
function toggleMaximizeViewport(vpId) {
  const grid = document.getElementById("quad-grid");
  const target = document.getElementById(vpId);
  if (!grid || !target) return;
  const isMax = target.classList.contains("maximized");
  grid.querySelectorAll(".vp-box.maximized").forEach((el) => el.classList.remove("maximized"));
  grid.classList.remove("has-maximized");
  grid.querySelectorAll(".vp-expand-btn").forEach((b) => { b.textContent = "⤢"; });
  if (!isMax) {
    target.classList.add("maximized");
    grid.classList.add("has-maximized");
    const btn = target.querySelector(".vp-expand-btn");
    if (btn) btn.textContent = "⤡";
  }
  requestAnimationFrame(() => {
    viewer3d.syncViewportSize();
    viewer.applyTransforms();
  });
}

function restoreMaximizedViewport() {
  const grid = document.getElementById("quad-grid");
  if (!grid || !grid.classList.contains("has-maximized")) return;
  grid.querySelectorAll(".vp-box.maximized").forEach((el) => el.classList.remove("maximized"));
  grid.classList.remove("has-maximized");
  grid.querySelectorAll(".vp-expand-btn").forEach((b) => { b.textContent = "⤢"; });
  requestAnimationFrame(() => {
    viewer3d.syncViewportSize();
    viewer.applyTransforms();
  });
}

document.querySelectorAll("#quad-grid .vp-box").forEach((box) => {
  box.addEventListener("dblclick", (e) => {
    if (e.target.closest("button, input, select, label")) return;
    if (viewer.wasRecentlyDragging && viewer.wasRecentlyDragging()) return;
    toggleMaximizeViewport(box.id);
  });
});
document.querySelectorAll(".vp-expand-btn[data-vp-max]").forEach((btn) => {
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleMaximizeViewport(btn.dataset.vpMax);
  });
});

// Navigation: Home & Back buttons
const btnBrandHome = document.getElementById("btn-brand-home");
if (btnBrandHome) btnBrandHome.addEventListener("click", goHomeWelcome);
const btnGoHome = document.getElementById("btn-go-home");
if (btnGoHome) btnGoHome.addEventListener("click", goHomeWelcome);
document.querySelectorAll("[data-back-prev]").forEach((b) => {
  b.addEventListener("click", () => switchView(prevViewName || "workspace"));
});

// Explicit 3-way Image / Overlay / Transparent Mask mode selector
document.querySelectorAll("[data-dmode]").forEach((btn) => {
  btn.addEventListener("click", () => setDisplayMode(btn.dataset.dmode));
});

document.getElementById("btn-toggle-crosshair").addEventListener("click", (e) => {
  viewer.showCrosshair = !viewer.showCrosshair;
  e.target.classList.toggle("active", viewer.showCrosshair);
  viewer.updateCrosshairs();
});

document.getElementById("btn-toggle-drawer").addEventListener("click", () => {
  document.getElementById("right-drawer").classList.toggle("collapsed");
});

async function applyPaletteSync(paletteId, customColors = null, resetCustom = false, silent = false) {
  const pid = PUBLICATION_PALETTES[paletteId] ? paletteId : DEFAULT_PALETTE_ID;
  state.paletteId = pid;
  if (resetCustom) {
    state.customLabelColors = {};
  } else if (customColors && typeof customColors === "object") {
    state.customLabelColors = { ...customColors };
  }
  const sel = document.getElementById("sel-palette");
  if (sel) sel.value = pid;
  // Immediate 0ms client-side 3D PBR & organ-swatch update
  viewer3d.setPalette(state.paletteId, state.customLabelColors);
  document.querySelectorAll("#organ-list .organ-item").forEach((row) => {
    const chk = row.querySelector(".organ-vis-chk");
    const colInp = row.querySelector(".organ-color-picker");
    const lid = chk ? Number(chk.dataset.lid) : 0;
    if (lid > 0) {
      const hex = colorForLabelId(lid, state.paletteId, state.customLabelColors);
      if (colInp) colInp.value = hex;
      if (chk) chk.style.accentColor = hex;
    }
  });
  try {
    await apiPost("/api/palette/set", {
      palette_id: state.paletteId,
      custom_label_colors: state.customLabelColors,
      reset_custom: !!resetCustom,
    });
    viewer.volRev += 1;
    if (viewer.shape) viewer.refreshAll();
  } catch {}
  scheduleSessionSave();
  if (!silent) {
    const meta = PUBLICATION_PALETTES[pid];
    toast(`已切换渲染配色：${meta ? meta.name : pid}（2D/3D 已实时同步）`);
  }
}

function apply3DBackground(hexColor, silent = false) {
  const hex = typeof hexColor === "string" && /^#[0-9a-fA-F]{6}$/.test(hexColor.trim())
    ? hexColor.trim().toUpperCase()
    : "#000000";
  state.bg3dColor = hex;
  viewer3d.setBackgroundColor(hex);
  document.querySelectorAll("[data-3d-bg]").forEach((b) => {
    b.classList.toggle("active", String(b.dataset["3dBg"] || "").toUpperCase() === hex);
  });
  const inp = document.getElementById("inp-3d-bg");
  if (inp) inp.value = hex;
  scheduleSessionSave();
  if (!silent) {
    const bgNames = { "#FFFFFF": "纯白底", "#000000": "纯黑底", "#E6EBF0": "浅灰底", "#0B1626": "深蓝底" };
    const label = bgNames[hex] || hex;
    toast(`已切换 3D 渲染背景：${label}`);
  }
}

document.querySelectorAll("[data-3d-bg]").forEach((btn) => {
  btn.addEventListener("click", () => apply3DBackground(btn.dataset["3dBg"], false));
});
document.getElementById("inp-3d-bg")?.addEventListener("input", (e) => {
  apply3DBackground(e.target.value, true);
});

document.getElementById("sel-palette")?.addEventListener("change", (e) => {
  applyPaletteSync(e.target.value, {}, true, false);
});
document.getElementById("btn-reset-palette")?.addEventListener("click", () => {
  applyPaletteSync(state.paletteId, {}, true, false);
});

document.getElementById("btn-organs-all").addEventListener("click", () => {
  state.visibleLabels = new Set(state.legend.map((x) => x.label_id));
  document.querySelectorAll("#organ-list input[type='checkbox']").forEach((c) => { c.checked = true; });
  viewer.visibleLabels = state.visibleLabels;
  viewer.refreshAll();
  viewer3d.syncVisibleLabels(state.visibleLabels);
});

document.getElementById("btn-organs-none").addEventListener("click", () => {
  state.visibleLabels = new Set();
  document.querySelectorAll("#organ-list input[type='checkbox']").forEach((c) => { c.checked = false; });
  viewer.visibleLabels = state.visibleLabels;
  viewer.refreshAll();
  viewer3d.syncVisibleLabels(state.visibleLabels);
});

// Export actions
document.getElementById("btn-export-render3d").addEventListener("click", async () => {
  try {
    toast("正在离线执行 PyVista/VTK 3D PBR 渲染...");
    const res = await apiPost("/api/export/render-3d", { selected_labels: Array.from(state.visibleLabels || []) });
    toast("已离线生成纯黑 + 透明背景高清 3D PBR 渲染图！");
    openFolder(res.out_dir);
  } catch (e) { toast(e.message, true); }
});

const homeSelectedIds = new Set();

function syncHomeSelectionToQueue() {
  if (!homeSelectedIds.size) return;
  const chosen = Array.from(homeSelectedIds)
    .map((id) => state.models.find((x) => x.id === id))
    .filter(Boolean);
  if (chosen.length) {
    state.modelQueue = chosen;
    state.selectedModel = chosen[0];
    document.getElementById("sel-model-name").textContent = chosen[0].name;
    document.getElementById("sel-model-meta").textContent = `${chosen[0].modality} · ${chosen[0].structures_count} 结构 · ${chosen[0].status_label} · ≥${chosen[0].vram_gb}GB`;
    renderQueueChips();
  }
}

function updateHomeSummary() {
  const el = document.getElementById("home-selected-summary");
  if (!el) return;
  if (!homeSelectedIds.size) {
    el.textContent = "尚未选择解剖部位或子标签 — 请在上方卡片切换部位并勾选，或直接导入影像";
  } else {
    let totalSubs = 0;
    const parts = Array.from(homeSelectedIds).map((id) => {
      const m = state.models.find((x) => x.id === id);
      const subs = getSelectedSubLabels(id);
      totalSubs += subs.length;
      const nm = m ? (m.task || m.id) : id;
      return subs.length ? `${nm}[${subs.length}项]` : nm;
    });
    const subTxt = totalSubs > 0 ? `（含 ${totalSubs} 个细分结构）` : "";
    el.textContent = `已选 ${homeSelectedIds.size} 个模型${subTxt}：${parts.slice(0, 4).join("、")}${parts.length > 4 ? "…" : ""}`;
  }
}

function applyHomeCardPreview(modKey, modelObj) {
  if (!modelObj) return;
  const vis = document.getElementById(`home-${modKey}-visual`);
  const cap = document.getElementById(`home-${modKey}-caption`);
  const badgeTxt = `${modKey.toUpperCase()} · ${modelObj.name.slice(0, 22)}`;
  if (vis) {
    if (modelObj.preview_url) {
      vis.innerHTML = `<img id="home-${modKey}-img" src="${modelObj.preview_url}" alt="${modelObj.name}" /><span class="mod-badge" id="home-${modKey}-badge">${badgeTxt}</span>`;
    } else {
      vis.innerHTML = `<div class="preview-unavailable"><b>暂无该部位公开样例</b><span style="margin-top:6px;">${modelObj.name}<br/>导入对应影像后自动生成三维渲染</span></div><span class="mod-badge" id="home-${modKey}-badge">${badgeTxt}</span>`;
    }
  }
  if (cap) cap.textContent = modelObj.preview_caption || "";
}

let homeFlatController = null;

function syncOverlapPolicyToWorkspaceUI(pol) {
  const mergeSel = document.getElementById("sel-merge-strategy");
  const modeSel = document.getElementById("sel-label-mode");
  if (pol === "merge_union") {
    if (mergeSel) mergeSel.value = "union";
    if (modeSel) modeSel.value = "single_nifti";
  } else if (pol === "merge_vote") {
    if (mergeSel) mergeSel.value = "vote";
    if (modeSel) modeSel.value = "single_nifti";
  } else if (pol === "keep_both") {
    if (mergeSel) mergeSel.value = "distinct";
    if (modeSel) modeSel.value = "per_category";
  } else {
    if (mergeSel) mergeSel.value = "distinct";
    if (modeSel) modeSel.value = "single_nifti";
  }
}

function renderHomeModalityTargets() {
  const onSelChange = () => {
    updateHomeSummary();
    syncHomeSelectionToQueue();
    syncOverlapPolicyToWorkspaceUI(getOverlapPolicy());
    scheduleSessionSave();
  };
  const onProceedFromBranch = () => {
    enterWorkspaceDirect();
  };
  homeFlatController = initFlatModalityHome(homeSelectedIds, onSelChange, loadRealDemo, onProceedFromBranch);
  updateHomeSummary();
}

function updateStep3ModeUI() {
  const hintEl = document.getElementById("step3-mode-hint");
  const btnTxt = document.getElementById("btn-run-seg-text");
  const count = state.batchCases.length;
  if (count > 0) {
    if (hintEl) hintEl.textContent = `当前：批量模式（共 ${count} 例）— 逐例运行所选模型，并将脱敏标签自动导出至输出目录。`;
    if (btnTxt) btnTxt.textContent = `开始批量分割（共 ${count} 例）`;
  } else {
    if (hintEl) hintEl.textContent = "当前：单病例模式 — 执行分割并将脱敏掩膜、定量报表自动保存到输出目录（单病例与批量统一在此启动）。";
    if (btnTxt) btnTxt.textContent = "开始分割";
  }
}

function renderBatchPanel() {
  const panel = document.getElementById("batch-panel");
  const listEl = document.getElementById("batch-case-list");
  const lblEl = document.getElementById("batch-count-label");
  if (!panel || !listEl || !lblEl) {
    updateStep3ModeUI();
    return;
  }
  if (!state.batchCases.length) {
    panel.style.display = "none";
    listEl.innerHTML = "";
    lblEl.textContent = "批量队列：已扫描 0 例";
    updateStep3ModeUI();
    return;
  }
  panel.style.display = "block";
  lblEl.textContent = `批量队列：已扫描 ${state.batchCases.length} 例`;
  listEl.innerHTML = "";
  state.batchCases.slice(0, 200).forEach((c) => {
    const isActive = state.activeBatchCaseId === c.id;
    const isDone = state.completedBatchIds.has(c.id);
    const row = document.createElement("div");
    row.style.cssText = `display:flex;justify-content:space-between;align-items:center;gap:6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding:3px 5px;border-radius:4px;cursor:pointer;border:1px solid ${isActive ? "var(--accent-primary)" : "transparent"};background:${isActive ? "rgba(88,166,255,0.14)" : "transparent"};`;
    const nm = document.createElement("span");
    nm.textContent = `${isDone ? "✓ " : ""}[${c.modality_hint || "AUTO"}] ${c.id}`;
    const srcName = String(c.path || "").split(/[\\/]/).pop() || "";
    const isNnunetCh = /_0000(\.[^.]+(\.gz)?)?$/i.test(srcName);
    const predLbl = isNnunetCh ? `${c.id}.nii.gz` : (c.id.toLowerCase().endsWith("_label") ? `${c.id}.nii.gz` : `${c.id}_label.nii.gz`);
    nm.title = `点击预览影像与标签\n源文件: ${c.path}\n默认标签名: ${predLbl}`;
    nm.style.cssText = `overflow:hidden;text-overflow:ellipsis;color:${isDone ? "#3fb950" : (isActive ? "var(--text-primary)" : "inherit")};`;
    const sz = document.createElement("span");
    sz.textContent = isDone ? "查看" : (c.kind === "dicom_dir" ? "DICOM" : (typeof c.size_mb === "number" ? `${c.size_mb}MB` : ""));
    sz.style.cssText = `color:${isDone ? "var(--accent-primary)" : "var(--text-muted)"};flex:0 0 auto;font-size:10.5px;`;
    row.appendChild(nm);
    row.appendChild(sz);
    row.addEventListener("click", () => previewBatchCase(c));
    listEl.appendChild(row);
  });
  if (state.batchCases.length > 200) {
    const more = document.createElement("div");
    more.style.cssText = "font-size:10.5px;color:var(--text-muted);padding-top:2px;";
    more.textContent = `... 其余 ${state.batchCases.length - 200} 例已加入队列`;
    listEl.appendChild(more);
  }
  updateStep3ModeUI();
  updateHomeWorkspaceButtons();
}

async function handleLoadFolder(folderPath, opts = {}) {
  if (!folderPath) return;
  if (state.activeRunKind && !opts.silentRestore) {
    toast("分割任务正在运行中，请先点击「取消」再切换文件夹（点「回到推理中页面」可直接返回）", true);
    return;
  }
  const myImportGen = typeof opts.importGen === "number" ? opts.importGen : ++state.importGen;
  try {
    const recursive = isScanRecursive();
    if (!opts.silentRestore) {
      toast(recursive ? "正在递归扫描文件夹及子目录中的医学影像..." : "正在扫描第一级目录中的医学影像（跳过子文件夹）...");
    }
    const res = await apiPost("/api/load-folder", { folder: folderPath, recursive }, 20000);
    if (myImportGen !== state.importGen || (state.activeRunKind && !opts.silentRestore)) return;
    if (state.isDemoLoaded) {
      await clearCurrentViewerDisplay({ silent: true, keepBatchInfo: true });
    }
    invalidateServerPreviews();
    state.batchGen += 1;
    state.lastBatchFolder = res.folder || folderPath;
    state.lastBatchOutDir = null;
    state.batchCases = res.cases || [];
    state.completedBatchIds = new Set();
    state.activeBatchCaseId = null;
    renderBatchPanel();
    syncHomeSelectionToQueue();
    showWorkspaceMPR();
    if (!opts.silentRestore) scheduleSessionSave(true);
    if (!state.batchCases.length) {
      if (!opts.silentRestore) {
        toast(res.truncated ? "扫描达到上限未发现影像，请选择更具体的子文件夹" : "该目录第一级下未发现可读取的医学影像（如需扫描子目录请勾选「包含子文件夹」）", true);
      }
      return;
    }
    const scopeTxt = recursive ? "含子目录" : "仅第一级目录";
    const truncNote = res.truncated ? "（已达扫描上限）" : "";
    document.getElementById("loaded-info").textContent = `批量模式（${scopeTxt}）：已发现 ${state.batchCases.length} 例${truncNote}（源只读）`;
    document.getElementById("step-1").classList.add("done");
    document.getElementById("step-num-1").textContent = "✓";
    document.getElementById("step-3").classList.add("active");
    if (opts.silentRestore) {
      const outDirTxt = (document.getElementById("inp-output-dir")?.value || "").trim();
      const outHint = outDirTxt ? ` · 输出目录已恢复` : "";
      toast(`已自动恢复上次工作区：${state.batchCases.length} 例影像（${scopeTxt}）${outHint}！`);
    } else {
      toast(`已发现 ${state.batchCases.length} 例医学影像（${scopeTxt}）${truncNote}！请在第 3 步指定输出目录并点击「开始批量分割」。`);
    }
  } catch (e) {
    if (!opts.silentRestore) toast(e.message, true);
  }
}

async function runBatchSegmentation() {
  if (!state.batchCases.length) {
    toast("请先点击「选择文件夹（批量多病例）」扫描影像", true);
    return;
  }
  syncHomeSelectionToQueue();
  const queue = state.modelQueue.length ? state.modelQueue : (state.selectedModel ? [state.selectedModel] : []);
  if (!queue.length) {
    toast("请至少选择一个分割模型", true);
    return;
  }
  const modelsPayload = queue.map((item) => {
    const roiSubset = getSelectedSubLabels(item.id);
    return {
      id: item.id,
      engine: item.engine,
      task: item.task,
      roi_subset: roiSubset,
      params: {
        fast: (item.id === "ts_total" || item.id === "ts_total_mr") ? Boolean(document.getElementById("chk-fast")?.checked) : false,
        fastest: false,
        ...(roiSubset.length ? { roi_subset: roiSubset } : {}),
      },
    };
  });
  const labelModeVal = (document.getElementById("sel-label-mode") && document.getElementById("sel-label-mode").value) || "single_nifti";
  const org = labelModeVal === "single_nifti" ? "per_case" : "by_class";
  const namingStyle = (document.getElementById("sel-naming-style") && document.getElementById("sel-naming-style").value) || "nnunet";
  const mergeStrategy = (document.getElementById("sel-merge-strategy") && document.getElementById("sel-merge-strategy").value) || "union";
  const customOutDir = (document.getElementById("inp-output-dir") && document.getElementById("inp-output-dir").value.trim()) || "";
  const skipExisting = document.getElementById("chk-skip-existing") ? document.getElementById("chk-skip-existing").checked : true;
  const autoDownload = document.getElementById("chk-auto-download") ? document.getElementById("chk-auto-download").checked : true;
  const deid = document.getElementById("chk-deid") ? document.getElementById("chk-deid").checked : true;
  const cleanMode = document.getElementById("chk-clean-mode") ? document.getElementById("chk-clean-mode").checked : true;

    // Clear any lingering demo or unrelated previous display before starting new batch segmentation
    if (state.isDemoLoaded || (viewer.shape && !state.batchCases.some((c) => c.id === state.activeBatchCaseId))) {
      await clearCurrentViewerDisplay({ silent: true, keepBatchInfo: true });
    }
    state.activeRunKind = "batch";
    state.previewSeq += 1;
    state.livePreviewPaused = false;
    state.lastAutoPreviewSeq = 0;
    state.lastAutoActiveSeq = 0;
    state.pendingLiveCase = null;
    state.lastBatchSnapshot = null;
    state.skippedBatchIds = new Set();
    state.rbMode = "batch";
    state.rbVisible = true;
    state.rbBatchDoneOrder = [];
    state.rbBatchMaskMap = new Map();
    state.rbPage = 1;
    openRightDrawerForBrowser();
    renderRightCaseBrowser();
    updateHomeWorkspaceButtons();
    updateLivePreviewPill();
    document.getElementById("btn-run-seg").disabled = true;
  document.getElementById("btn-cancel-seg").disabled = false;
  document.getElementById("seg-progress").style.width = "3%";
  const msgEl = document.getElementById("seg-msg");
  msgEl.style.color = "";
  msgEl.textContent = "正在启动批量分割预检...";
  const openBtn = document.getElementById("btn-open-batch-out");
  if (openBtn) openBtn.style.display = "none";

  try {
    const res = await apiPost("/api/batch/start", {
      cases: state.batchCases,
      models: modelsPayload,
      organization: org,
      naming_style: namingStyle,
      merge_strategy: mergeStrategy,
      output_dir: customOutDir,
      existing_policy: skipExisting ? "skip" : "overwrite",
      auto_download: autoDownload,
      privacy_deidentify: deid,
      clean_mode: cleanMode,
    });
    state.lastBatchOutDir = res.out_dir;
    if (res && typeof res.preview_token === "number") {
      state.serverPreviewToken = Math.max(state.serverPreviewToken, res.preview_token);
    }
    pollBatchStatus();
  } catch (e) {
    state.activeRunKind = null;
    updateHomeWorkspaceButtons();
    updateLivePreviewPill();
    document.getElementById("btn-run-seg").disabled = false;
    document.getElementById("btn-cancel-seg").disabled = true;
    msgEl.style.color = "#f85149";
    msgEl.textContent = e.message || "批量启动失败";
    toast(e.message, true);
  }
}

function pollBatchStatus() {
  clearInterval(state.batchPollTimer);
  state.batchPollTimer = setInterval(async () => {
    try {
      const { batch } = await apiGet("/api/batch/status");
      state.lastBatchSnapshot = batch;
      document.getElementById("seg-progress").style.width = `${batch.progress || 0}%`;
      const msgEl = document.getElementById("seg-msg");
      msgEl.style.color = batch.state === "failed" ? "#f85149" : "";
      msgEl.textContent = batch.message || "";
      if (batch.out_dir) state.lastBatchOutDir = batch.out_dir;

      let rbDirty = false;
      if (Array.isArray(batch.completed_case_ids) && batch.completed_case_ids.length) {
        let addedAny = false;
        batch.completed_case_ids.forEach((cid) => {
          if (!state.completedBatchIds.has(cid)) {
            state.completedBatchIds.add(cid);
            state.rbBatchDoneOrder.unshift(cid);
            addedAny = true;
            rbDirty = true;
          }
        });
        if (addedAny) renderBatchPanel();
      }
      if (Array.isArray(batch.skipped_case_ids) && batch.skipped_case_ids.length) {
        batch.skipped_case_ids.forEach((cid) => {
          if (!state.skippedBatchIds.has(cid)) {
            state.skippedBatchIds.add(cid);
            rbDirty = true;
          }
        });
      }
      updateHomeWorkspaceButtons(batch);

      const latest = batch.latest_completed_case;
      const latestIsNew = Boolean(latest && Number(latest.seq || 0) > state.lastAutoPreviewSeq);
      if (latest && latest.case_id && latest.mask_path) {
        state.rbBatchMaskMap.set(latest.case_id, latest.mask_path);
      }
      const activeC = batch.active_case;
      if (activeC && Number(activeC.seq || 0) > state.lastAutoActiveSeq) {
        state.lastAutoActiveSeq = Number(activeC.seq || 0);
        rbDirty = true;
        const alreadyCompletedSame = latestIsNew && latest.case_id === activeC.case_id;
        if (!alreadyCompletedSame && getLivePreviewMode() !== "off" && !state.livePreviewPaused) {
          enqueueLiveBatchPreview({
            case_id: activeC.case_id,
            path: activeC.path,
            mask_path: "",
            image_only: true,
            batch_out_dir: batch.out_dir || state.lastBatchOutDir || "",
          });
        }
      }
      if (rbDirty && state.rbVisible) renderRightCaseBrowser();

      if (latestIsNew) {
        state.lastAutoPreviewSeq = Number(latest.seq || 0);
        enqueueLiveBatchPreview(latest);
      }

      if (["completed", "failed", "cancelled"].includes(batch.state)) {
        clearInterval(state.batchPollTimer);
        state.activeRunKind = null;
        document.getElementById("btn-run-seg").disabled = false;
        document.getElementById("btn-cancel-seg").disabled = true;
        updateHomeWorkspaceButtons(batch);
        updateLivePreviewPill();
        if (batch.state === "completed") {
          document.getElementById("step-3").classList.add("done");
          document.getElementById("step-num-3").textContent = "✓";
          if ((batch.succeeded || 0) > 0 && state.batchCases.length) {
            const failedIds = new Set((batch.failed_items || []).map((x) => x.case_id));
            let firstGood = null;
            state.batchCases.forEach((c) => {
              if (!failedIds.has(c.id)) {
                state.completedBatchIds.add(c.id);
                if (!firstGood) firstGood = c;
              }
            });
            renderBatchPanel();
            if (getLivePreviewMode() === "off" && firstGood) {
              previewBatchCase(firstGood, true);
            } else if (latest && latest.path && !state.livePreviewPaused) {
              previewBatchCase(
                { id: latest.case_id, path: latest.path },
                true,
                { isAutoLive: true, render3d: true, maskPath: latest.mask_path || "", batchOutDir: batch.out_dir || state.lastBatchOutDir || "" },
              );
            } else if (!state.activeBatchCaseId && firstGood) {
              previewBatchCase(firstGood, true);
            }
          }
        }
        const openBtn = document.getElementById("btn-open-batch-out");
        if (openBtn && state.lastBatchOutDir) openBtn.style.display = "block";
        toast(batch.message || "批量任务结束", batch.state === "failed");
      }
    } catch {}
  }, 1000);
}

function applyHomeSelectionsForWorkspace() {
  if (state.activeRunKind) return false;
  if (!homeSelectedIds.size) return false;
  const ovs = detectCrossModelOverlaps(homeSelectedIds);
  const pol = getOverlapPolicy();
  syncOverlapPolicyToWorkspaceUI(pol);
  if (ovs.length && pol === "prefer_best") {
    const rm = applyBestMetricDeduplication(homeSelectedIds);
    if (rm > 0) {
      homeFlatController?.refresh?.();
      updateHomeSummary();
      toast(`已按官方指标自动去重 ${rm} 项跨模型重复结构，优先保留高 Dice 模型！`);
    }
  }
  const chosen = Array.from(homeSelectedIds)
    .map((id) => state.models.find((x) => x.id === id))
    .filter(Boolean);
  if (chosen.length) {
    state.modelQueue = chosen;
    selectModel(chosen[0]);
    renderQueueChips();
    if (chosen.length > 1 && (pol === "merge_union" || pol === "merge_vote")) {
      toast(`已选择 ${chosen.length} 个模型，将按「${pol === "merge_union" ? "并集" : "共识投票"}」合并为同一个标签并保存为单个 .nii.gz 文件！`);
    }
    scheduleSessionSave();
    return true;
  }
  return false;
}

function enterWorkspaceDirect() {
  const updated = applyHomeSelectionsForWorkspace();
  switchView("workspace");
  showWorkspaceMPR();
  if (state.activeRunKind === "batch") {
    toast("已直接返回正在运行的批量推理工作台（推理未中断）");
  } else if (updated && state.batchCases.length) {
    toast(`已更新所选模型，保留当前 ${state.batchCases.length} 例批量队列`);
  }
}

const btnHomeReturnWs = document.getElementById("btn-home-return-ws");
if (btnHomeReturnWs) {
  btnHomeReturnWs.addEventListener("click", enterWorkspaceDirect);
}

const btnHomeProceed = document.getElementById("btn-home-proceed");
if (btnHomeProceed) {
  btnHomeProceed.addEventListener("click", async () => {
    // If inference is already running OR a batch folder / volume is already loaded,
    // enter the workspace directly WITHOUT forcing the user to re-pick a file or folder!
    if (state.activeRunKind || state.batchCases.length > 0 || viewer.shape) {
      enterWorkspaceDirect();
      return;
    }
    const updated = applyHomeSelectionsForWorkspace();
    if (updated) {
      toast(`已加载 ${state.modelQueue.length} 项模型至分割队列，请选择影像开始分割！`);
    }
    const fp = await pickImageFile();
    if (fp) {
      await handleLoadPath(fp);
    } else {
      showWorkspaceMPR();
    }
  });
}

const btnPickOut = document.getElementById("btn-pick-outdir");
if (btnPickOut) {
  btnPickOut.addEventListener("click", async () => {
    const dir = await pickOutputDir();
    if (dir) {
      document.getElementById("inp-output-dir").value = dir;
      scheduleSessionSave(true);
      toast(`已设置自定义输出目录：${dir}`);
    }
  });
}
const inpOutDir = document.getElementById("inp-output-dir");
if (inpOutDir) {
  inpOutDir.addEventListener("change", () => scheduleSessionSave(true));
  inpOutDir.addEventListener("input", () => {
    if (state.sessionRestoring) return;
    clearTimeout(state.sessionSaveTimer);
    state.sessionSaveTimer = setTimeout(persistSessionNow, 150);
  });
}
const selScanScope = document.getElementById("sel-scan-scope");
if (selScanScope) {
  selScanScope.addEventListener("change", () => {
    if (state.lastBatchFolder && state.activeRunKind !== "batch") {
      handleLoadFolder(state.lastBatchFolder);
    }
  });
}
["chk-clean-mode", "chk-skip-existing", "chk-auto-download", "chk-deid", "sel-label-mode", "sel-naming-style", "sel-merge-strategy", "sel-live-preview"].forEach((id) => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("change", () => {
    scheduleSessionSave();
    if (id === "sel-live-preview") {
      if (getLivePreviewMode() === "off") {
        invalidateServerPreviews();
      } else {
        state.previewSeq += 1;
        if (getLivePreviewMode() === "2d_only") {
          viewer3d.clearAll();
        }
      }
      updateLivePreviewPill();
      if (getLivePreviewMode() !== "off" && !state.livePreviewPaused && state.lastBatchSnapshot?.latest_completed_case) {
        enqueueLiveBatchPreview(state.lastBatchSnapshot.latest_completed_case);
      }
    }
  });
});

const wsMultiSearch = document.getElementById("ws-multi-model-search");
if (wsMultiSearch) {
  wsMultiSearch.addEventListener("input", () => renderWorkspaceMultiModelList());
}

document.getElementById("btn-export-separate").addEventListener("click", async () => {
  try {
    const nstyle = (document.getElementById("sel-naming-style") && document.getElementById("sel-naming-style").value) || "nnunet";
    toast(`正在按类别分文件夹导出无重叠脱敏标签（${nstyle.toUpperCase()} 命名）...`);
    const res = await apiPost("/api/export/separate-labels", {
      selected_labels: Array.from(state.visibleLabels || []),
      naming_style: nstyle,
    });
    toast(`已独立保存 ${res.count} 个无重叠类别掩膜！`);
    openFolder(res.folder);
  } catch (e) { toast(e.message, true); }
});

document.getElementById("btn-export-trans").addEventListener("click", async () => {
  try {
    const res = await apiPost("/api/export/transparent-png", { selected_labels: Array.from(state.visibleLabels || []) });
    state.outputs.transparent_dir = res.out_dir;
    toast("已导出透明 RGBA 叠加 PNG（背景 Alpha=0）");
    openFolder(res.out_dir);
  } catch (e) { toast(e.message, true); }
});

document.getElementById("btn-export-blender").addEventListener("click", async () => {
  try {
    const res = await apiPost("/api/export/meshes", { selected_labels: Array.from(state.visibleLabels || []) });
    toast(`已导出 ${res.count} 个脱敏 STL 网格及 render_in_blender.py！`);
    openFolder(res.mesh_dir);
  } catch (e) { toast(e.message, true); }
});

document.getElementById("btn-open-report").addEventListener("click", () => openLocalPath(state.outputs.html_report_path));
document.getElementById("btn-open-excel").addEventListener("click", () => openLocalPath(state.outputs.excel_path));
document.getElementById("btn-open-outdir").addEventListener("click", () => openFolder(state.outputs.output_dir));

// Cases & Settings actions
document.getElementById("btn-cases-refresh").addEventListener("click", refreshCases);
document.getElementById("btn-cases-cohort").addEventListener("click", async () => {
  try {
    const res = await apiPost("/api/export/cohort");
    toast("队列汇总 Excel 已生成！");
    openLocalPath(res.path);
  } catch (e) { toast(e.message, true); }
});

async function runGuardedAction(btn, fn) {
  if (btn) btn.disabled = true;
  try {
    await fn();
  } catch (e) {
    toast(e && e.message ? e.message : "操作失败", true);
  } finally {
    if (btn) btn.disabled = false;
  }
}

const btnMirrorGh = document.getElementById("btn-mirror-gh");
if (btnMirrorGh) btnMirrorGh.addEventListener("click", () => {
  const el = document.getElementById("set-mirror-prefix");
  if (el) el.value = "https://gh-proxy.com/";
});
const btnMirrorClr = document.getElementById("btn-mirror-clear");
if (btnMirrorClr) btnMirrorClr.addEventListener("click", () => {
  const el = document.getElementById("set-mirror-prefix");
  if (el) el.value = "";
});

document.getElementById("btn-refresh-docker").addEventListener("click", (ev) =>
  runGuardedAction(ev.currentTarget, async () => {
    const docker = await apiGet("/api/docker/status");
    updateRuntimeBadge(state.config, docker, null);
    toast("Docker 状态已刷新");
  })
);

document.getElementById("btn-save-settings").addEventListener("click", (ev) =>
  runGuardedAction(ev.currentTarget, async () => {
    const mode = document.getElementById("set-exec-mode").value;
    const mirror_prefix = (document.getElementById("set-mirror-prefix")?.value || "").trim();
    const registry_url = (document.getElementById("set-registry-url")?.value || "").trim();
    const res = await apiPost("/api/settings/save", { execution_mode: mode, mirror_prefix, registry_url });
    state.config = res.config;
    const docker = await apiGet("/api/docker/status");
    updateRuntimeBadge(state.config, docker, null);
    toast("设置已保存！");
  })
);

document.getElementById("btn-sync-shortcut").addEventListener("click", (ev) =>
  runGuardedAction(ev.currentTarget, async () => {
    const mode = document.getElementById("set-shortcut-mode").value;
    const res = await apiPost("/api/shortcut/sync", { mode });
    document.getElementById("shortcut-status-box").innerHTML = `<b>状态：</b>已同步！<br/><b>文件：</b>${res.shortcut_path}<br/><b>目标：</b>${res.target} ${res.arguments}`;
    toast("桌面快捷方式已同步更新（含真实 3D 分割建模图标）！");
  })
);

document.getElementById("btn-rm-shortcut").addEventListener("click", (ev) =>
  runGuardedAction(ev.currentTarget, async () => {
    await apiPost("/api/shortcut/remove");
    document.getElementById("shortcut-status-box").innerHTML = `<b>状态：</b>已移除桌面快捷方式`;
    toast("已移除桌面快捷方式");
  })
);

// Session-Scoped Right-Drawer Segmented & Multi-Case Browser (starts empty & hidden on every app launch)
function openRightDrawerForBrowser() {
  const drawer = document.getElementById("right-drawer");
  if (drawer && drawer.classList.contains("collapsed")) {
    drawer.classList.remove("collapsed");
    requestAnimationFrame(() => {
      viewer3d.syncViewportSize();
      viewer.applyTransforms();
    });
  }
}

function getRightBrowserEntries() {
  const q = (state.rbSearch || "").trim().toLowerCase();
  const filter = state.rbFilter || "segmented";
  const out = [];

  if (state.rbMode === "batch") {
    const byId = new Map();
    (state.batchCases || []).forEach((c) => byId.set(c.id, c));
    const added = new Set();

    const activeC = state.lastBatchSnapshot && state.lastBatchSnapshot.active_case;
    if (filter === "all" && activeC && activeC.case_id && !state.completedBatchIds.has(activeC.case_id)) {
      const base = byId.get(activeC.case_id) || { id: activeC.case_id, path: activeC.path || "" };
      if (base.path) {
        out.push({
          id: base.id,
          path: base.path,
          mask_path: "",
          mask_dir: state.lastBatchOutDir || "",
          has_mask: false,
          status: "running",
        });
        added.add(base.id);
      }
    }

    // Newest segmented cases first
    (state.rbBatchDoneOrder || []).forEach((cid) => {
      if (added.has(cid)) return;
      const base = byId.get(cid);
      if (!base || !base.path) return;
      out.push({
        id: base.id,
        path: base.path,
        mask_path: state.rbBatchMaskMap.get(cid) || "",
        mask_dir: state.lastBatchOutDir || "",
        has_mask: true,
        status: "new",
      });
      added.add(cid);
    });

    // Any completed IDs not yet in rbBatchDoneOrder
    state.completedBatchIds.forEach((cid) => {
      if (added.has(cid)) return;
      const base = byId.get(cid);
      if (!base || !base.path) return;
      out.push({
        id: base.id,
        path: base.path,
        mask_path: state.rbBatchMaskMap.get(cid) || "",
        mask_dir: state.lastBatchOutDir || "",
        has_mask: true,
        status: "new",
      });
      added.add(cid);
    });

    // Already-existing skipped labels
    state.skippedBatchIds.forEach((cid) => {
      if (added.has(cid)) return;
      const base = byId.get(cid);
      if (!base || !base.path) return;
      out.push({
        id: base.id,
        path: base.path,
        mask_path: "",
        mask_dir: state.lastBatchOutDir || "",
        has_mask: true,
        status: "existing",
      });
      added.add(cid);
    });

    if (filter === "all") {
      (state.batchCases || []).forEach((c) => {
        if (added.has(c.id) || !c.path) return;
        out.push({
          id: c.id,
          path: c.path,
          mask_path: "",
          mask_dir: state.lastBatchOutDir || "",
          has_mask: false,
          status: "pending",
        });
        added.add(c.id);
      });
    }
  } else if (state.rbMode === "browse") {
    const items = state.rbBrowseItems || [];
    const paired = items.filter((it) => it.has_mask);
    const unpaired = items.filter((it) => !it.has_mask);
    const ordered = filter === "segmented" ? paired : [...paired, ...unpaired];
    ordered.forEach((it) => out.push(it));
  }

  if (!q) return out;
  return out.filter((it) => String(it.id || "").toLowerCase().includes(q));
}

function renderRightCaseBrowser() {
  const panel = document.getElementById("right-case-browser");
  const listEl = document.getElementById("rb-case-list");
  const titleEl = document.getElementById("rb-title");
  const pillEl = document.getElementById("rb-count-pill");
  const pagerEl = document.getElementById("rb-pager");
  const pageInfoEl = document.getElementById("rb-page-info");
  const prevBtn = document.getElementById("btn-rb-prev");
  const nextBtn = document.getElementById("btn-rb-next");
  if (!panel || !listEl) return;

  if (!state.rbVisible || state.rbMode === "idle") {
    panel.style.display = "none";
    listEl.innerHTML = "";
    return;
  }

  panel.style.display = "flex";
  const allEntries = getRightBrowserEntries();
  if (state.rbMode === "batch") {
    const segTotal = state.completedBatchIds.size + state.skippedBatchIds.size;
    if (titleEl) titleEl.textContent = "已分割病例列表";
    if (pillEl) pillEl.textContent = `${segTotal} / ${state.batchCases.length}`;
  } else {
    const pairedTotal = (state.rbBrowseItems || []).filter((x) => x.has_mask).length;
    if (titleEl) titleEl.textContent = "影像+标签浏览列表";
    if (pillEl) pillEl.textContent = `${pairedTotal} / ${(state.rbBrowseItems || []).length}`;
  }

  const lim = state.rbLimit || "20";
  let shown = allEntries;
  let totalPages = 1;
  if (lim === "all") {
    totalPages = Math.max(1, Math.ceil(allEntries.length / state.rbPageSize));
    state.rbPage = Math.max(1, Math.min(totalPages, state.rbPage || 1));
    const start = (state.rbPage - 1) * state.rbPageSize;
    shown = allEntries.slice(start, start + state.rbPageSize);
    if (pagerEl) pagerEl.style.display = totalPages > 1 ? "flex" : "none";
    if (pageInfoEl) pageInfoEl.textContent = `第 ${state.rbPage}/${totalPages} 页 (共 ${allEntries.length} 例)`;
    if (prevBtn) prevBtn.disabled = state.rbPage <= 1;
    if (nextBtn) nextBtn.disabled = state.rbPage >= totalPages;
  } else {
    const n = Math.max(5, Number(lim) || 20);
    shown = allEntries.slice(0, n);
    if (pagerEl) pagerEl.style.display = "none";
  }

  listEl.innerHTML = "";
  if (!shown.length) {
    const empty = document.createElement("div");
    empty.style.cssText = "font-size:11px;color:var(--text-muted);padding:12px 6px;text-align:center;";
    empty.textContent = state.rbMode === "batch"
      ? (state.activeRunKind === "batch" ? "正在分割首例，完成后将自动出现在此列表..." : "当前筛选下暂无已分割病例")
      : "当前筛选下无匹配病例（可切换「全部病例」或清空搜索）";
    listEl.appendChild(empty);
    return;
  }

  const frag = document.createDocumentFragment();
  shown.forEach((item) => {
    const row = document.createElement("div");
    const isActive = state.activeBatchCaseId === item.id;
    row.className = "rb-item" + (isActive ? " active" : "");
    row.title = `点击立即加载 2D 叠加与 3D 渲染\n影像: ${item.path}${item.mask_path ? `\n标签: ${item.mask_path}` : ""}`;

    const nm = document.createElement("span");
    nm.className = "rb-item-name";
    nm.textContent = item.id;

    const badge = document.createElement("span");
    if (item.status === "new") {
      badge.className = "rb-badge new";
      badge.textContent = "✓ 新分割";
    } else if (item.status === "existing") {
      badge.className = "rb-badge existing";
      badge.textContent = state.rbMode === "browse" ? "影像+标签" : "✓ 已有";
    } else if (item.status === "running") {
      badge.className = "rb-badge running";
      badge.textContent = "分割中";
    } else {
      badge.className = "rb-badge pending";
      badge.textContent = state.rbMode === "browse" ? "仅影像" : "待分割";
    }

    row.appendChild(nm);
    row.appendChild(badge);
    row.addEventListener("click", () => {
      previewBatchCase(
        { id: item.id, path: item.path },
        false,
        {
          render3d: true,
          maskPath: item.mask_path || "",
          batchOutDir: item.mask_dir || state.lastBatchOutDir || "",
          imageOnly: item.status === "running",
        }
      );
    });
    frag.appendChild(row);
  });

  if (lim !== "all" && allEntries.length > shown.length) {
    const hint = document.createElement("div");
    hint.style.cssText = "font-size:10px;color:var(--text-muted);text-align:center;padding:4px 2px;";
    hint.textContent = `当前显示前 ${shown.length} 例（共 ${allEntries.length} 例）· 切「全部 (分页)」可上下翻看全部`;
    frag.appendChild(hint);
  }
  listEl.appendChild(frag);
}

function applyBrowseScanResult(res, opts = {}) {
  const cases = Array.isArray(res && res.cases) ? res.cases : [];
  if (!cases.length) {
    toast("未发现可浏览的医学影像或标签文件", true);
    return;
  }
  state.rbMode = "browse";
  state.rbVisible = true;
  state.rbBrowseItems = cases;
  state.rbBrowseImageDir = res.image_dir || state.rbBrowseImageDir || "";
  state.rbBrowseLabelDir = res.label_dir || state.rbBrowseLabelDir || "";
  state.rbPage = 1;
  const pairedCnt = Number(res.paired_count || 0);
  // If user loaded pairs, default to showing segmented pairs; if only images, show all
  state.rbFilter = pairedCnt > 0 ? "segmented" : "all";
  const filtSel = document.getElementById("sel-rb-filter");
  if (filtSel) filtSel.value = state.rbFilter;

  switchView("workspace");
  showWorkspaceMPR();
  openRightDrawerForBrowser();
  renderRightCaseBrowser();

  toast(`右侧浏览列表已加载 ${cases.length} 例（其中 ${pairedCnt} 例已自动配对标签），点击任意病例即可 2D+3D 预览！`);
  if (opts.autoPreviewFirst) {
    const first = cases.find((c) => c.has_mask) || cases[0];
    if (first && first.path) {
      previewBatchCase(
        { id: first.id, path: first.path },
        true,
        { render3d: true, maskPath: first.mask_path || "", batchOutDir: first.mask_dir || "" }
      );
    }
  }
}

async function browseLoadDirs() {
  if (state.activeRunKind === "single") {
    toast("当前正在执行单病例分割，请等待完成后再加载浏览目录。", true);
    return;
  }
  const imgDir = await pickBatchFolder();
  if (!imgDir) return;
  try {
    toast("正在扫描目录并自动配对已有分割标签...");
    const outHint = (document.getElementById("inp-output-dir")?.value || "").trim();
    let res = await apiPost("/api/browse/scan-pairs", {
      image_dir: imgDir,
      label_dir: outHint,
      recursive: isScanRecursive(),
    }, 20000);
    if (res && res.total > 0 && res.paired_count === 0) {
      toast("未在同级目录自动发现标签文件夹，请继续选择对应的标签文件夹（取消则仅浏览原图）");
      const lblDir = await pickOutputDir();
      if (lblDir) {
        res = await apiPost("/api/browse/scan-pairs", {
          image_dir: imgDir,
          label_dir: lblDir,
          recursive: isScanRecursive(),
        }, 20000);
      }
    }
    applyBrowseScanResult(res, { autoPreviewFirst: true });
  } catch (e) {
    toast(e.message || "扫描浏览目录失败", true);
  }
}

async function browseLoadFiles() {
  if (state.activeRunKind === "single") {
    toast("当前正在执行单病例分割，请等待完成后再加载浏览文件。", true);
    return;
  }
  const files = await pickMultiFiles();
  if (!files || !files.length) return;
  try {
    toast(`正在配对选中的 ${files.length} 个影像/标签文件...`);
    const res = await apiPost("/api/browse/scan-pairs", {
      paths: files,
      recursive: false,
    }, 20000);
    applyBrowseScanResult(res, { autoPreviewFirst: true });
  } catch (e) {
    toast(e.message || "加载多文件浏览失败", true);
  }
}

async function browseReloadCurrent() {
  const imgDir = state.rbMode === "browse"
    ? (state.rbBrowseImageDir || state.lastBatchFolder || "")
    : (state.lastBatchFolder || state.rbBrowseImageDir || "");
  const lblDir = state.rbMode === "browse"
    ? (state.rbBrowseLabelDir || (document.getElementById("inp-output-dir")?.value || "").trim() || state.lastBatchOutDir || "")
    : (state.lastBatchOutDir || (document.getElementById("inp-output-dir")?.value || "").trim() || state.rbBrowseLabelDir || "");
  if (!imgDir && !lblDir) {
    toast("暂无可重扫的目录，请先点击「选目录」或「选文件」加载。", true);
    return;
  }
  try {
    toast("正在重新扫描目录与已有分割标签...");
    const res = await apiPost("/api/browse/scan-pairs", {
      image_dir: imgDir,
      label_dir: lblDir,
      recursive: isScanRecursive(),
    }, 20000);
    applyBrowseScanResult(res, { autoPreviewFirst: false });
  } catch (e) {
    toast(e.message || "重新扫描失败", true);
  }
}

async function clearRightCaseBrowser() {
  state.rbVisible = false;
  state.rbMode = "idle";
  state.rbBrowseItems = [];
  state.rbBrowseImageDir = "";
  state.rbBrowseLabelDir = "";
  state.rbBatchDoneOrder = [];
  state.rbBatchMaskMap = new Map();
  state.rbSearch = "";
  state.rbPage = 1;
  const searchEl = document.getElementById("inp-rb-search");
  if (searchEl) searchEl.value = "";
  renderRightCaseBrowser();
  try { await apiPost("/api/browse/clear", {}); } catch (_) {}
  toast("已清空右侧病例浏览列表（重启软件也会自动保持清零）");
}

document.getElementById("btn-browse-pairs")?.addEventListener("click", browseLoadDirs);
document.getElementById("btn-batch-browse-existing")?.addEventListener("click", browseReloadCurrent);
document.getElementById("btn-rb-load-dirs")?.addEventListener("click", browseLoadDirs);
document.getElementById("btn-rb-load-files")?.addEventListener("click", browseLoadFiles);
document.getElementById("btn-rb-reload")?.addEventListener("click", browseReloadCurrent);
document.getElementById("btn-rb-clear")?.addEventListener("click", clearRightCaseBrowser);
document.getElementById("sel-rb-limit")?.addEventListener("change", (e) => {
  state.rbLimit = e.target.value || "20";
  state.rbPage = 1;
  renderRightCaseBrowser();
});
document.getElementById("sel-rb-filter")?.addEventListener("change", (e) => {
  state.rbFilter = e.target.value || "segmented";
  state.rbPage = 1;
  renderRightCaseBrowser();
});
document.getElementById("inp-rb-search")?.addEventListener("input", (e) => {
  state.rbSearch = e.target.value || "";
  state.rbPage = 1;
  renderRightCaseBrowser();
});
document.getElementById("btn-rb-prev")?.addEventListener("click", () => {
  if (state.rbPage > 1) { state.rbPage -= 1; renderRightCaseBrowser(); }
});
document.getElementById("btn-rb-next")?.addEventListener("click", () => {
  state.rbPage += 1;
  renderRightCaseBrowser();
});

// Draggable Left-Sidebar Width Resizer (persisted in localStorage)
(function initLeftRailResizer() {
  const DEFAULT_W = 332;
  const MIN_W = 250;
  const MAX_W = 540;
  const STORAGE_KEY = "medseg_left_w";
  const resizer = document.getElementById("left-rail-resizer");
  const root = document.documentElement;

  const applyWidth = (px, persist = false) => {
    const maxAllowed = Math.min(MAX_W, Math.max(MIN_W, Math.floor(window.innerWidth * 0.48)));
    const clamped = Math.round(Math.max(MIN_W, Math.min(maxAllowed, Number(px) || DEFAULT_W)));
    root.style.setProperty("--left-w", `${clamped}px`);
    if (persist) {
      try { localStorage.setItem(STORAGE_KEY, String(clamped)); } catch (_) {}
    }
    return clamped;
  };

  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) applyWidth(Number(saved), false);
  } catch (_) {}

  if (!resizer) return;

  let dragging = false;
  let lastWidth = DEFAULT_W;

  const onMove = (ev) => {
    if (!dragging) return;
    const x = typeof ev.clientX === "number" ? ev.clientX : 0;
    lastWidth = applyWidth(x, false);
    if (viewer && typeof viewer.applyTransforms === "function") viewer.applyTransforms();
  };

  const onUp = () => {
    if (!dragging) return;
    dragging = false;
    resizer.classList.remove("is-resizing");
    document.body.style.cursor = "";
    document.body.style.userSelect = "";
    window.removeEventListener("mousemove", onMove);
    window.removeEventListener("mouseup", onUp);
    applyWidth(lastWidth, true);
    if (viewer && typeof viewer.applyTransforms === "function") viewer.applyTransforms();
    window.dispatchEvent(new Event("resize"));
  };

  resizer.addEventListener("mousedown", (ev) => {
    if (ev.button !== 0) return;
    ev.preventDefault();
    dragging = true;
    resizer.classList.add("is-resizing");
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  });

  resizer.addEventListener("dblclick", () => {
    lastWidth = applyWidth(DEFAULT_W, true);
    if (viewer && typeof viewer.applyTransforms === "function") viewer.applyTransforms();
    window.dispatchEvent(new Event("resize"));
    toast(`左侧栏宽度已恢复默认 (${DEFAULT_W}px)`);
  });
})();

// ============================================================================
// In-App Software Auto-Update Check, Verified Download & One-Click Upgrade
// ============================================================================
let appUpdatePollTimer = null;
let appUpdateSnapshot = null;

function renderAppUpdateUI(upd) {
  if (!upd) return;
  appUpdateSnapshot = upd;
  const curV = upd.current_version || "3.1.0";
  const latV = upd.latest_version || "";
  const hasUpd = Boolean(upd.has_update && latV);
  const dlState = upd.download_state || "idle";
  const isDownloading = dlState === "downloading" || dlState === "verifying";
  const isReady = dlState === "ready" && Boolean(upd.can_auto_apply);
  const pct = Math.max(0, Math.min(100, Number(upd.progress || 0)));

  const pill = document.getElementById("btn-app-update-pill");
  if (pill) {
    if (hasUpd) {
      pill.style.display = "inline-flex";
      if (isReady) pill.textContent = `⬆ v${latV} 已就绪 · 立即升级`;
      else if (isDownloading) pill.textContent = `⬇ 更新下载 ${pct}%`;
      else pill.textContent = `⬆ 新版 v${latV} · 一键更新`;
    } else {
      pill.style.display = "none";
    }
  }

  const verBadge = document.getElementById("upd-ver-badge");
  if (verBadge) {
    verBadge.textContent = hasUpd ? `当前 v${curV} → 最新 v${latV}` : `当前 v${curV}`;
  }
  const statusBox = document.getElementById("upd-status-box");
  if (statusBox) {
    const sizeTxt = upd.asset_size_mb ? `（安装包约 ${upd.asset_size_mb} MB）` : "";
    if (upd.message) statusBox.textContent = `${upd.message}${hasUpd && dlState === "idle" ? sizeTxt : ""}`;
  }

  const rawRelUrl = String(upd.release_url || "").trim();
  const relUrl = /^https:\/\/github\.com\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+(\/|$)/.test(rawRelUrl)
    ? rawRelUrl
    : "https://github.com/sshuaichai/3D-MedSeg-Hub/releases";
  const l1 = document.getElementById("link-upd-release");
  const l2 = document.getElementById("link-upd-modal-release");
  if (l1) l1.href = relUrl;
  if (l2) l2.href = relUrl;

  const pWrap = document.getElementById("upd-progress-wrap");
  const pBar = document.getElementById("upd-progress-bar");
  const pTxt = document.getElementById("upd-progress-text");
  if (pWrap) pWrap.style.display = (isDownloading || isReady) ? "flex" : "none";
  if (pBar) pBar.style.width = `${pct}%`;
  if (pTxt) pTxt.textContent = upd.message || "";

  const btnDl = document.getElementById("btn-upd-download");
  const btnCan = document.getElementById("btn-upd-cancel");
  const btnApp = document.getElementById("btn-upd-apply");
  if (btnDl) btnDl.style.display = (hasUpd && !isDownloading && !isReady) ? "" : "none";
  if (btnCan) btnCan.style.display = isDownloading ? "" : "none";
  if (btnApp) btnApp.style.display = isReady ? "" : "none";

  // Modal elements
  const mTitle = document.getElementById("upd-modal-title");
  const mSum = document.getElementById("upd-modal-summary");
  const mNotes = document.getElementById("upd-modal-notes");
  const mpWrap = document.getElementById("upd-modal-prog-wrap");
  const mpBar = document.getElementById("upd-modal-prog-bar");
  const mpTxt = document.getElementById("upd-modal-prog-text");
  const mBtnDl = document.getElementById("btn-upd-modal-download");
  const mBtnCan = document.getElementById("btn-upd-modal-cancel");
  const mBtnApp = document.getElementById("btn-upd-modal-apply");

  if (mTitle) mTitle.textContent = hasUpd ? `发现新版本 v${latV}` : `软件版本 v${curV}`;
  if (mSum) {
    const sz = upd.asset_size_mb ? ` · 约 ${upd.asset_size_mb} MB` : "";
    mSum.textContent = hasUpd
      ? `当前版本 v${curV}，最新正式版 v${latV}${sz}。支持在 APP 内直接下载安装包、校验官方 SHA-256 并自动原地覆盖升级。`
      : (upd.message || `当前已是最新版本 v${curV}。`);
  }
  if (mNotes) {
    if (upd.release_notes) {
      mNotes.textContent = upd.release_notes;
      mNotes.style.display = "block";
    } else {
      mNotes.style.display = "none";
    }
  }
  if (mpWrap) mpWrap.style.display = (isDownloading || isReady || dlState === "error") ? "block" : "none";
  if (mpBar) mpBar.style.width = `${pct}%`;
  if (mpTxt) mpTxt.textContent = upd.message || "";
  if (mBtnDl) mBtnDl.style.display = (hasUpd && !isDownloading && !isReady) ? "" : "none";
  if (mBtnCan) mBtnCan.style.display = isDownloading ? "" : "none";
  if (mBtnApp) mBtnApp.style.display = isReady ? "" : "none";

  if (isDownloading) {
    if (!appUpdatePollTimer) {
      appUpdatePollTimer = setInterval(pollAppUpdateStatus, 650);
    }
  } else if (appUpdatePollTimer) {
    clearInterval(appUpdatePollTimer);
    appUpdatePollTimer = null;
  }
}

async function pollAppUpdateStatus() {
  try {
    const res = await apiGet("/api/app-update/status", 10000);
    if (res && res.update) renderAppUpdateUI(res.update);
  } catch {}
}

async function checkAppUpdates(force = false, opts = {}) {
  const silent = !!opts.silent;
  const btn = document.getElementById("btn-upd-check");
  if (btn) { btn.disabled = true; btn.textContent = "正在检查..."; }
  try {
    const res = await apiPost("/api/app-update/check", { force }, 18000);
    if (res && res.update) {
      renderAppUpdateUI(res.update);
      if (!silent) {
        if (res.update.has_update) {
          toast(`发现新版本 v${res.update.latest_version}，可点击一键下载并升级！`);
        } else if (res.update.check_state === "error") {
          toast(res.update.message || "检查更新失败", true);
        } else {
          toast(`当前已是最新版本 v${res.update.current_version}`);
        }
      }
    }
  } catch (e) {
    if (!silent) toast(`检查软件更新失败: ${e.message}`, true);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "检查软件更新"; }
  }
}

async function startAppUpdateDownload() {
  try {
    const res = await apiPost("/api/app-update/download", {}, 15000);
    if (res && res.update) renderAppUpdateUI(res.update);
    toast("已开始在后台下载新版安装包并自动校验 SHA-256...");
  } catch (e) {
    toast(e.message || "启动下载失败", true);
  }
}

async function cancelAppUpdateDownload() {
  try {
    const res = await apiPost("/api/app-update/cancel", {}, 10000);
    if (res && res.update) renderAppUpdateUI(res.update);
    toast("已取消更新下载");
  } catch (e) {
    toast(e.message || "取消失败", true);
  }
}

async function applyAppUpdateNow() {
  try {
    const res = await apiPost("/api/app-update/apply", {}, 20000);
    toast(res.message || "正在启动安装程序覆盖升级...");
    if (res && res.should_quit && res.upgrade_attempt_id) {
      setTimeout(() => { quitForUpdate(res.upgrade_attempt_id); }, 300);
    }
  } catch (e) {
    toast(e.message || "无法启动安装升级", true);
  }
}

function openAppUpdateModal() {
  const m = document.getElementById("app-update-modal");
  if (m) m.style.display = "flex";
  if (appUpdateSnapshot) renderAppUpdateUI(appUpdateSnapshot);
}
function closeAppUpdateModal() {
  const m = document.getElementById("app-update-modal");
  if (m) m.style.display = "none";
}

document.getElementById("btn-app-update-pill")?.addEventListener("click", openAppUpdateModal);
document.getElementById("btn-upd-modal-close")?.addEventListener("click", closeAppUpdateModal);
document.getElementById("app-update-modal")?.addEventListener("click", (e) => {
  if (e.target && e.target.id === "app-update-modal") closeAppUpdateModal();
});
document.getElementById("btn-upd-check")?.addEventListener("click", () => checkAppUpdates(true, { silent: false }));
document.getElementById("btn-upd-download")?.addEventListener("click", startAppUpdateDownload);
document.getElementById("btn-upd-modal-download")?.addEventListener("click", startAppUpdateDownload);
document.getElementById("btn-upd-cancel")?.addEventListener("click", cancelAppUpdateDownload);
document.getElementById("btn-upd-modal-cancel")?.addEventListener("click", cancelAppUpdateDownload);
document.getElementById("btn-upd-apply")?.addEventListener("click", applyAppUpdateNow);
document.getElementById("btn-upd-modal-apply")?.addEventListener("click", applyAppUpdateNow);

bootstrap().catch((e) => toast(`启动失败: ${e.message}`, true));
