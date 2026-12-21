// Flat 3-Modality Tabbed Home Catalog (CT / MRI / US)
// Displays ALL models by ecosystem family (TotalSegmentator -> CADS -> MONAI -> Other)
// with EVERY sub-label & numeric ID laid out flat for instant cross-model selection,
// plus real-time canonical overlap detection & official benchmark Dice priority resolution.
import { apiGet } from "./api.js";
import { clearSelectedSubLabels, getSelectedSubLabels, selectedSubLabelsMap } from "./label_selector.js";

export { getSelectedSubLabels };

const catalogCache = new Map(); // modality -> catalog JSON
let catalogEpoch = 0; // incremented on invalidate so stale in-flight fetches never repopulate cache
let demosCache = null; // { ct: [], mri: [], us: [] }
let activeModality = "ct";
let searchQuery = "";
let onlyInstalled = false;
let overlapPolicy = "prefer_best"; // "prefer_best" | "merge_union" | "merge_vote" | "keep_both"
let activeSharedGroupKey = ""; // e.g. "ct:lung_nodules"
const modelMetaIndex = new Map(); // modelId -> model entry from catalog

// Curated clinical duplicate/overlapping target branches per modality page (CT / MRI / US)
// Clicking any small target pill expands all candidate models for that target so clinicians can
// pick which models to run together and merge into ONE unified label or compare side-by-side.
const SHARED_TARGET_GROUPS = {
  ct: [
    {
      id: "lung_nodules",
      label: "肺结节 / 肺癌",
      desc: "4 套公开 CT 肺结节与肺癌权重（TotalSegmentator + MIC-DKFZ LIDC / MSD / NSCLC），支持多模型联合并集或投票合并为单一标签",
      modelIds: ["ts_lung_nodules", "nnunet_lidc_nodules", "nnunet_msd_lung", "nnunet_nsclc_radiomics"],
      defaultSubLabels: { ts_lung_nodules: ["lung_nodules"] },
    },
    {
      id: "kidney_tumor",
      label: "肾肿瘤 / 肾脏精细",
      desc: "肾肿瘤、肾囊肿与增强 CT 肾皮质/髓质/肾盂多模型联合对比与融合",
      modelIds: ["kits23_kidney_tumor", "monai_renal_cect", "monai_renal_unest", "ts_kidney_cysts"],
    },
    {
      id: "liver_lesions",
      label: "肝肿瘤 / 肝血管 / 肝八段",
      desc: "肝脏病灶、LiTS 肝肿瘤、肝内血管与 Couinaud 八段联合推理",
      modelIds: ["ts_liver_lesions", "lits_liver_tumor", "ts_liver_vessels", "ts_liver_segments"],
      defaultSubLabels: { lits_liver_tumor: ["liver_tumor"] },
    },
    {
      id: "lymph_nodes",
      label: "纵隔 / 胸腹淋巴结",
      desc: "LNQ2023 纵隔淋巴结与 TCIA 胸腹部淋巴结多模型候选",
      modelIds: ["lnq2023_mediastinal_lymph_nodes", "ct_thoracoabdominal_lymph_nodes"],
    },
    {
      id: "wholebody_ct",
      label: "全身多器官 (CT)",
      desc: "TotalSegmentator v3 / CADS / MONAI / MOOSE 全身解剖基准对比",
      modelIds: ["ts_total", "cads_551", "monai_wholebody_ct", "moose_clin_ct_organs"],
    },
    {
      id: "abdomen_ct",
      label: "腹部多脏器 (CT)",
      desc: "BTCV SwinUNETR / AMOS22 / Synapse / 儿童腹部 CT 多模型对比",
      modelIds: ["monai_btcv_swin_unetr", "amos22_abdomen_ct_mr", "nnunet_synapse_180", "monai_pediatric_abdomen_ct"],
    },
    {
      id: "vertebrae_ct",
      label: "脊柱椎体 (CT)",
      desc: "TotalSegmentator 椎体主体/后处理增强版与 CADS 全脊柱椎体对比",
      modelIds: ["ts_vertebrae_body", "ts_vertebrae_pp", "cads_552", "ts_total"],
    },
    {
      id: "headneck_ct",
      label: "头颈 OAR / 肌群",
      desc: "头颈部放疗危及器官、腺体窦腔与肌群多模型对比",
      modelIds: ["cads_558", "ts_head_glands_cavities", "ts_headneck_bones_vessels", "ts_headneck_muscles", "ts_head_muscles"],
    },
  ],
  mri: [
    {
      id: "brain_tumor_mr",
      label: "脑肿瘤 / 脑胶质瘤",
      desc: "MONAI BraTS / nnU-Net BraTS 2020 / BrainSSL 3 套 MRI 脑肿瘤模型联合推理与合并",
      modelIds: ["monai_brats_mri", "nnunet_brats2020_368", "mri_brainssl_tumor"],
    },
    {
      id: "brain_anatomy_mr",
      label: "全脑解剖 / 脑结构",
      desc: "MONAI 全脑 133 脑区 UNEST、TotalSegmentator MRI 与脑动脉瘤模型",
      modelIds: ["monai_whole_brain_mri", "ts_total_mr", "ts_brain_aneurysm"],
    },
    {
      id: "abdomen_body_mr",
      label: "全身 / 腹部 MRI 器官",
      desc: "TotalSegmentator MRI 50 器官、AMOS22 腹部多脏器与躯干轮廓",
      modelIds: ["ts_total_mr", "amos22_abdomen_ct_mr", "ts_body_mr"],
    },
    {
      id: "liver_mr",
      label: "肝脏分段与病灶 (MRI)",
      desc: "MRI 肝脏 Couinaud 八段与 MRI 肝肿瘤病灶联合分割",
      modelIds: ["ts_liver_segments_mr", "ts_liver_lesions_mr"],
    },
  ],
  us: [
    {
      id: "cardiac_us",
      label: "心脏超声 / 左心室",
      desc: "CAMUS ONNX / EchoGAINS nnU-Net / EchoNet-Dynamic / MedSAM 2 共 4 套心脏超声权重联合融合",
      modelIds: ["us_camus_cardiac", "us_camus_nnunet_echogains", "us_echonet_dynamic", "us_medsam2_heart"],
    },
    {
      id: "breast_us",
      label: "乳腺结节 / 病灶",
      desc: "BUSI U-Net ResNet34 ONNX 与 BUSI 良/恶性双类 nnU-Net v2 联合推理",
      modelIds: ["us_busi_breast", "us_breast_nnunet_candidate"],
    },
    {
      id: "fetal_us",
      label: "胎头 / 胎儿产科",
      desc: "LaborView 产科超声、HC18 胎头与 UltraSam 胎儿腹部联合对比与合并",
      modelIds: ["us_laborview_obstetric", "us_hc18_fetal_head", "us_ultrasam_fetal_abdomen"],
      defaultSubLabels: { us_laborview_obstetric: ["fetal_head"] },
    },
    {
      id: "general_us",
      label: "通用多部位超声",
      desc: "UltraSam US-43d 与 SAMUS US30K 通用基础超声分割模型",
      modelIds: ["us_ultrasam_us43d", "us_samus_us30k"],
    },
  ],
};

export function invalidateCatalogCache() {
  catalogEpoch += 1;
  catalogCache.clear();
  modelMetaIndex.clear();
}

export async function fetchPublicDemos() {
  if (demosCache) return demosCache;
  try {
    const res = await apiGet("/api/demos");
    demosCache = res.by_modality || { ct: [], mri: [], us: [] };
  } catch {
    demosCache = { ct: [], mri: [], us: [] };
  }
  return demosCache;
}

export function getOverlapPolicy() {
  return overlapPolicy;
}

export function setOverlapPolicy(policy) {
  const valid = ["prefer_best", "merge_union", "merge_vote", "keep_both"];
  overlapPolicy = valid.includes(policy) ? policy : "prefer_best";
  return overlapPolicy;
}

export async function fetchModalityCatalog(modality) {
  const m = modality === "mr" ? "mri" : (modality || "ct");
  if (catalogCache.has(m)) return catalogCache.get(m);
  const myEpoch = catalogEpoch;
  const data = await apiGet(`/api/label-catalog?modality=${encodeURIComponent(m)}`);
  if (myEpoch === catalogEpoch) {
    catalogCache.set(m, data);
    (data.families || []).forEach((fam) => {
      (fam.models || []).forEach((mod) => modelMetaIndex.set(mod.id, mod));
    });
  }
  return data;
}

/**
 * Compute real-time cross-model anatomical overlaps across all checked models/sub-labels.
 * Returns array of { canonical, zh, winner, losers, candidates } sorted by impact.
 */
export function detectCrossModelOverlaps(selectedIdsSet) {
  const byCanon = new Map(); // canonical -> [{ model, label }]
  selectedIdsSet.forEach((mid) => {
    const mod = modelMetaIndex.get(mid);
    if (!mod || !Array.isArray(mod.labels) || !mod.labels.length) return;
    const subSet = selectedSubLabelsMap.get(mid);
    const chosenLabels = subSet && subSet.size > 0
      ? mod.labels.filter((l) => subSet.has(l.key))
      : mod.labels;
    chosenLabels.forEach((lbl) => {
      const c = lbl.canonical || lbl.key;
      if (!c) return;
      if (!byCanon.has(c)) byCanon.set(c, []);
      byCanon.get(c).push({ model: mod, label: lbl });
    });
  });

  const overlaps = [];
  byCanon.forEach((entries, canonical) => {
    const uniqModels = new Set(entries.map((e) => e.model.id));
    if (uniqModels.size < 2) return;
    // Rank candidates by official benchmark_score (published Dice primary, training cohort & installed secondary)
    const sorted = [...entries].sort((a, b) => {
      const sa = Number(a.model.benchmark_score || 0);
      const sb = Number(b.model.benchmark_score || 0);
      if (sb !== sa) return sb - sa;
      return (b.model.installed ? 1 : 0) - (a.model.installed ? 1 : 0);
    });
    const winner = sorted[0];
    const losers = sorted.slice(1);
    overlaps.push({
      canonical,
      zh: winner.label.zh || canonical,
      winner,
      losers,
      candidates: sorted,
    });
  });
  return overlaps;
}

/**
 * Automatically deduplicate overlapping sub-labels in-place by keeping ONLY the highest-metric
 * winning model for every overlapping organ.
 */
export function applyBestMetricDeduplication(selectedIdsSet) {
  const overlaps = detectCrossModelOverlaps(selectedIdsSet);
  if (!overlaps.length) return 0;

  // First ensure any full-selected model involved in an overlap expands to explicit label set
  const toRemove = new Map(); // modelId -> Set<labelKey>
  overlaps.forEach((ov) => {
    ov.losers.forEach(({ model, label }) => {
      if (!toRemove.has(model.id)) toRemove.set(model.id, new Set());
      toRemove.get(model.id).add(label.key);
    });
  });

  let removedCount = 0;
  toRemove.forEach((rmKeys, mid) => {
    const mod = modelMetaIndex.get(mid);
    if (!mod) return;
    let curSet = selectedSubLabelsMap.get(mid);
    if (!curSet || curSet.size === 0) {
      curSet = new Set((mod.labels || []).map((l) => l.key));
      selectedSubLabelsMap.set(mid, curSet);
    }
    rmKeys.forEach((k) => {
      if (curSet.delete(k)) removedCount += 1;
    });
    if (curSet.size === 0) {
      selectedSubLabelsMap.delete(mid);
      selectedIdsSet.delete(mid);
    }
  });
  return removedCount;
}

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtDiceBadge(mod) {
  const parts = [];
  if (mod.benchmark_dice !== null && mod.benchmark_dice !== undefined) {
    parts.push(`Dice ${Number(mod.benchmark_dice).toFixed(3)}`);
  }
  if (mod.train_n) {
    parts.push(`训练 ${Number(mod.train_n).toLocaleString()} 例`);
  }
  return parts.join(" · ") || "公开基准";
}

export function initFlatModalityHome(selectedIdsSet, onSelectionChange, onLoadDemo, onProceedToWorkspace) {
  const catalogEl = document.getElementById("home-flat-catalog");
  const demoStripEl = document.getElementById("home-demo-strip");
  const sharedBranchEl = document.getElementById("home-shared-targets");
  const overlapEl = document.getElementById("home-overlap-bar");
  const searchEl = document.getElementById("home-flat-search");
  const onlyInstEl = document.getElementById("home-only-installed");
  const clearAllBtn = document.getElementById("btn-home-clear-all");
  if (!catalogEl) return;

  const MOD_LABELS = { ct: "CT", mri: "MRI 磁共振", us: "超声 (US)" };

  const renderSharedTargetBranch = (mod, cat) => {
    if (!sharedBranchEl) return;
    const modModelMap = new Map();
    (cat.families || []).forEach((fam) => {
      (fam.models || []).forEach((m) => modModelMap.set(m.id, m));
    });

    const rawGroups = SHARED_TARGET_GROUPS[mod] || [];
    const groups = rawGroups
      .map((g) => ({
        ...g,
        key: `${mod}:${g.id}`,
        models: g.modelIds.map((id) => modModelMap.get(id)).filter(Boolean),
      }))
      .filter((g) => g.models.length >= 2);

    if (!groups.length) {
      sharedBranchEl.style.display = "none";
      sharedBranchEl.innerHTML = "";
      return;
    }

    sharedBranchEl.style.display = "flex";
    const activeGroup = groups.find((g) => g.key === activeSharedGroupKey) || null;

    sharedBranchEl.innerHTML = `
      <div class="hf-shared-head">
        <div class="hf-shared-title">
          <span>同目标多模型联合挑选分支（${MOD_LABELS[mod] || mod.toUpperCase()}）</span>
        </div>
        <span class="hf-shared-hint">点击下方重复病灶/器官名称展开全部可选模型，自由勾选多个模型联合推理并合并为单一标签</span>
      </div>
      <div class="hf-shared-pills" id="hf-shared-pills"></div>
      <div class="hf-shared-drawer" id="hf-shared-drawer" style="display:${activeGroup ? "flex" : "none"};"></div>
    `;

    const pillsWrap = sharedBranchEl.querySelector("#hf-shared-pills");
    groups.forEach((g) => {
      const selInGrp = g.models.filter((m) => selectedIdsSet.has(m.id)).length;
      const readyInGrp = g.models.filter((m) => m.installed).length;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "hf-shared-pill" + (activeGroup && activeGroup.key === g.key ? " active" : "") + (selInGrp > 0 ? " has-sel" : "");
      btn.dataset.sharedGroup = g.id;
      btn.title = `${g.desc}（共 ${g.models.length} 套模型，${readyInGrp} 套本地已就绪）`;
      const cntTxt = selInGrp > 0 ? `${selInGrp}/${g.models.length} 已选` : `${g.models.length} 模型`;
      btn.innerHTML = `<span>${escHtml(g.label)}</span><span class="hf-shared-pill-cnt">${cntTxt}</span>`;
      btn.addEventListener("click", () => {
        activeSharedGroupKey = activeSharedGroupKey === g.key ? "" : g.key;
        renderSharedTargetBranch(mod, cat);
      });
      pillsWrap.appendChild(btn);
    });

    if (activeGroup) {
      const drawer = sharedBranchEl.querySelector("#hf-shared-drawer");
      const selModels = activeGroup.models.filter((m) => selectedIdsSet.has(m.id));
      const readyModels = activeGroup.models.filter((m) => m.installed);
      drawer.innerHTML = `
        <div class="hf-shared-drawer-head">
          <div>
            <b>${escHtml(activeGroup.label)}</b>
            <span style="color:var(--text-muted);margin-left:8px;font-size:11px;">${escHtml(activeGroup.desc)}</span>
          </div>
          <button type="button" class="mini-pill" id="btn-shared-close">收起</button>
        </div>
        <div class="hf-shared-model-list" id="hf-shared-model-list"></div>
        <div class="hf-shared-drawer-actions">
          <div class="hf-shared-btn-group">
            <button type="button" class="mini-pill" id="btn-shared-sel-ready">全选已就绪 (${readyModels.length})</button>
            <button type="button" class="mini-pill" id="btn-shared-sel-all">全选本组 (${activeGroup.models.length})</button>
            <button type="button" class="mini-pill" id="btn-shared-clear">清空本组</button>
          </div>
          <div class="hf-shared-btn-group">
            <button type="button" class="btn btn-sm btn-primary" id="btn-shared-merge-union" title="仅合并本组勾选模型对同一目标的预测（并集 OR），保存为单个统一标签 .nii.gz 文件">合并为同一标签 (并集) 去推理 →</button>
            <button type="button" class="btn btn-sm" id="btn-shared-merge-vote" title="仅合并本组勾选模型：2 模型取交集 (2/2)、3+ 模型取过半数共识，保存为单个统一标签 .nii.gz 文件">共识投票合并 (交集/过半) →</button>
            <button type="button" class="btn btn-sm" id="btn-shared-keep-distinct" title="保留每个模型各自的独立类别并分目录防重叠保存，便于 2D/3D 对比">分别保留各模型 →</button>
          </div>
        </div>
      `;

      const selectGroupModel = (m) => {
        selectedIdsSet.add(m.id);
        const defSubs = activeGroup.defaultSubLabels && activeGroup.defaultSubLabels[m.id];
        if (Array.isArray(defSubs) && defSubs.length) {
          selectedSubLabelsMap.set(m.id, new Set(defSubs));
        } else {
          clearSelectedSubLabels(m.id);
        }
      };

      const listEl = drawer.querySelector("#hf-shared-model-list");
      activeGroup.models.forEach((m) => {
        const isChecked = selectedIdsSet.has(m.id);
        const statusCls = m.installed ? "st-ok" : (m.status_tier === "downloadable" ? "st-dl" : "st-slot");
        const statusTxt = m.installed ? "已就绪" : (m.status_tier === "downloadable" ? "可自动下载" : "社区槽位");
        const row = document.createElement("label");
        row.className = "hf-shared-model-row" + (isChecked ? " is-checked" : "");
        row.innerHTML = `
          <input type="checkbox" class="hr-checkbox" ${isChecked ? "checked" : ""} />
          <div class="hf-shared-model-body">
            <div class="hf-shared-model-name">${escHtml(m.name)} <span class="hf-id-tag">${escHtml(m.id)}</span></div>
            <div class="hf-model-meta">
              <span class="hf-pill ${statusCls}">${statusTxt}</span>
              <span class="hf-pill st-dice">${fmtDiceBadge(m)}</span>
              <span class="hf-pill">≤${m.vram_gb}GB</span>
            </div>
            <div class="hf-shared-model-prov">
              <b>来源：</b>${escHtml(m.training_data || "公开数据集")}<br/>
              <b>指标：</b>${escHtml(m.metrics || "见详情")}
            </div>
          </div>
        `;
        const chk = row.querySelector("input[type='checkbox']");
        chk.addEventListener("change", () => {
          if (chk.checked) {
            selectGroupModel(m);
          } else {
            selectedIdsSet.delete(m.id);
            clearSelectedSubLabels(m.id);
          }
          if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
          renderCurrent();
        });
        listEl.appendChild(row);
      });

      drawer.querySelector("#btn-shared-close")?.addEventListener("click", () => {
        activeSharedGroupKey = "";
        renderSharedTargetBranch(mod, cat);
      });
      drawer.querySelector("#btn-shared-sel-ready")?.addEventListener("click", () => {
        const targets = readyModels.length ? readyModels : activeGroup.models;
        targets.forEach((m) => selectGroupModel(m));
        if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
        renderCurrent();
      });
      drawer.querySelector("#btn-shared-sel-all")?.addEventListener("click", () => {
        activeGroup.models.forEach((m) => selectGroupModel(m));
        if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
        renderCurrent();
      });
      drawer.querySelector("#btn-shared-clear")?.addEventListener("click", () => {
        activeGroup.models.forEach((m) => { selectedIdsSet.delete(m.id); clearSelectedSubLabels(m.id); });
        if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
        renderCurrent();
      });

      const launchWithPolicy = (pol) => {
        let chosenInGrp = activeGroup.models.filter((m) => selectedIdsSet.has(m.id));
        if (!chosenInGrp.length) {
          chosenInGrp = readyModels.length ? readyModels : activeGroup.models;
        }
        if (pol === "merge_union" || pol === "merge_vote") {
          // Scope single-target fusion strictly to this target group so unrelated organ models are never contaminated into label 1
          const keepIds = new Set(chosenInGrp.map((m) => m.id));
          Array.from(selectedIdsSet).forEach((id) => {
            if (!keepIds.has(id)) {
              selectedIdsSet.delete(id);
              clearSelectedSubLabels(id);
            }
          });
          chosenInGrp.forEach((m) => selectGroupModel(m));
        } else {
          chosenInGrp.forEach((m) => selectGroupModel(m));
        }
        overlapPolicy = pol;
        if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
        renderCurrent();
        if (typeof onProceedToWorkspace === "function") {
          onProceedToWorkspace(pol);
        }
      };

      drawer.querySelector("#btn-shared-merge-union")?.addEventListener("click", () => launchWithPolicy("merge_union"));
      drawer.querySelector("#btn-shared-merge-vote")?.addEventListener("click", () => launchWithPolicy("merge_vote"));
      drawer.querySelector("#btn-shared-keep-distinct")?.addEventListener("click", () => launchWithPolicy("keep_both"));
      void selModels;
    }
  };

  const renderDemoStrip = async (mod) => {
    if (!demoStripEl) return;
    const byMod = await fetchPublicDemos();
    const list = byMod[mod] || [];
    if (!list.length) {
      demoStripEl.style.display = "none";
      demoStripEl.innerHTML = "";
      return;
    }
    demoStripEl.style.display = "";
    demoStripEl.innerHTML = `
      <div class="hf-demo-strip-head">
        <div class="hf-demo-strip-title">
          <span>${MOD_LABELS[mod] || mod.toUpperCase()} 公开真实示例</span>
          <span class="hf-demo-strip-count">共 ${list.length} 个实测病例</span>
        </div>
        <span class="hf-demo-strip-hint">点击任意示例即刻载入 2D 切片叠加与交互式 3D 模型</span>
      </div>
      <div class="hf-demo-grid"></div>
    `;
    const grid = demoStripEl.querySelector(".hf-demo-grid");
    list.forEach((d) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "hf-demo-card";
      btn.dataset.demoId = d.demo_id;
      const badge = d.has_sequences
        ? `4 序列 · ${d.structures_count} 结构`
        : `${d.structures_count} 结构`;
      btn.innerHTML = `
        <div class="hf-demo-thumb-wrap">
          ${d.preview_url ? `<img src="${d.preview_url}" alt="${d.title}" loading="lazy" />` : ""}
          <span class="hf-demo-badge">${badge}</span>
        </div>
        <div class="hf-demo-body">
          <div class="hf-demo-name" title="${d.title}">${d.title}</div>
          <div class="hf-demo-sub" title="${d.subtitle}">${d.subtitle}</div>
          <div class="hf-demo-cta">一键载入并查看 3D →</div>
        </div>
      `;
      btn.addEventListener("click", () => {
        if (typeof onLoadDemo === "function") {
          onLoadDemo(d.modality, d.demo_id, d.title);
        }
      });
      grid.appendChild(btn);
    });
  };

  const updateDemoButtons = (mod) => {
    const bCt = document.getElementById("btn-welcome-demo");
    const bMr = document.getElementById("btn-welcome-demo-mri");
    const bUs = document.getElementById("btn-welcome-demo-us");
    if (bCt) bCt.style.display = mod === "ct" ? "" : "none";
    if (bMr) bMr.style.display = mod === "mri" ? "" : "none";
    if (bUs) bUs.style.display = mod === "us" ? "" : "none";
  };

  const renderOverlapBanner = (overlaps) => {
    if (!overlapEl) return;
    if (!overlaps.length) {
      overlapEl.style.display = "none";
      overlapEl.innerHTML = "";
      return;
    }
    overlapEl.style.display = "flex";
    const previewItems = overlaps.slice(0, 4).map((ov) => {
      const w = ov.winner.model;
      const l = ov.losers[0].model;
      const wd = w.benchmark_dice ? `Dice ${w.benchmark_dice.toFixed(3)}` : "综合优选";
      const ld = l.benchmark_dice ? `Dice ${l.benchmark_dice.toFixed(3)}` : "较低";
      return `<b>${ov.zh}</b>（优选 ${w.id} [${wd}] > ${l.id} [${ld}]）`;
    });
    const more = overlaps.length > 4 ? ` 等共 ${overlaps.length} 处` : "";
    const policyNote = overlapPolicy === "merge_union"
      ? `<span style="color:var(--accent-primary);font-weight:600;">· 当前策略：合并多模型预测到同一目标并保存为一个标签 (并集)</span>`
      : overlapPolicy === "merge_vote"
        ? `<span style="color:var(--accent-primary);font-weight:600;">· 当前策略：多模型共识投票合并为同一个标签</span>`
        : "";
    overlapEl.innerHTML = `
      <div class="hf-ov-text">
        <span class="hf-ov-badge">⚠ 检测到 ${overlaps.length} 处跨模型重复解剖结构</span>
        <span>${previewItems.join("；")}${more}</span>
        ${policyNote}
      </div>
      <div class="hf-ov-actions">
        <button type="button" class="mini-pill ${overlapPolicy === "prefer_best" ? "active" : ""}" id="btn-ov-prefer">优选高指标模型 (推荐)</button>
        <button type="button" class="mini-pill ${overlapPolicy === "merge_union" ? "active" : ""}" id="btn-ov-merge-union" title="将多个模型对同一目标的预测按并集融合，保存为一个统一标签 (.nii.gz)">合并为同一标签 (并集)</button>
        <button type="button" class="mini-pill ${overlapPolicy === "merge_vote" ? "active" : ""}" id="btn-ov-merge-vote" title="2 模型取交集 (2/2)、3+ 模型取过半数共识，融合为一个统一标签 (.nii.gz)">合并为同一标签 (交集/投票)</button>
        <button type="button" class="mini-pill ${overlapPolicy === "keep_both" ? "active" : ""}" id="btn-ov-keep">保留双模型分别保存</button>
        <button type="button" class="btn btn-sm btn-primary" id="btn-ov-dedup-now" style="padding:3px 10px;font-size:11px;">一键按指标去重</button>
      </div>
    `;
    overlapEl.querySelector("#btn-ov-prefer")?.addEventListener("click", () => {
      overlapPolicy = "prefer_best";
      if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
      renderCurrent();
    });
    overlapEl.querySelector("#btn-ov-merge-union")?.addEventListener("click", () => {
      overlapPolicy = "merge_union";
      if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
      renderCurrent();
    });
    overlapEl.querySelector("#btn-ov-merge-vote")?.addEventListener("click", () => {
      overlapPolicy = "merge_vote";
      if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
      renderCurrent();
    });
    overlapEl.querySelector("#btn-ov-keep")?.addEventListener("click", () => {
      overlapPolicy = "keep_both";
      if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
      renderCurrent();
    });
    overlapEl.querySelector("#btn-ov-dedup-now")?.addEventListener("click", () => {
      applyBestMetricDeduplication(selectedIdsSet);
      overlapPolicy = "prefer_best";
      if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
      renderCurrent();
    });
  };

  const renderCurrent = async () => {
    updateDemoButtons(activeModality);
    renderDemoStrip(activeModality);
    catalogEl.innerHTML = `<div class="ls-empty">正在加载 ${activeModality.toUpperCase()} 全部公开模型与子标签...</div>`;
    let cat;
    try {
      cat = await fetchModalityCatalog(activeModality);
    } catch (e) {
      catalogEl.innerHTML = `<div class="ls-empty">加载失败: ${e.message}</div>`;
      return;
    }

    const cntEl = document.getElementById(`tab-cnt-${activeModality}`);
    if (cntEl) cntEl.textContent = `(${cat.total_models}模型 · ${cat.total_labels}标签)`;
    renderSharedTargetBranch(activeModality, cat);

    const overlaps = detectCrossModelOverlaps(selectedIdsSet);
    const overlapKeySet = new Set(); // "modelId|labelKey"
    overlaps.forEach((ov) => {
      ov.candidates.forEach(({ model, label }) => overlapKeySet.add(`${model.id}|${label.key}`));
    });
    renderOverlapBanner(overlaps);
    if (clearAllBtn) clearAllBtn.style.display = selectedIdsSet.size ? "" : "none";

    const q = searchQuery.trim().toLowerCase();
    catalogEl.innerHTML = "";
    let renderedModels = 0;

    (cat.families || []).forEach((fam) => {
      const famModels = (fam.models || []).filter((m) => {
        if (onlyInstalled && !m.installed) return false;
        if (!q) return true;
        const headerMatch = `${m.name} ${m.id} ${fam.title} ${m.training_data}`.toLowerCase().includes(q);
        const labelMatch = (m.labels || []).some((l) => `#${l.id} ${l.id} ${l.zh} ${l.en} ${l.key}`.toLowerCase().includes(q));
        return headerMatch || labelMatch;
      });
      if (!famModels.length) return;

      const sec = document.createElement("section");
      sec.className = "hf-family";
      const fHead = document.createElement("div");
      fHead.className = "hf-family-head";
      fHead.innerHTML = `<h2>${fam.title}</h2><span class="hf-family-desc">${fam.description} · 共 ${famModels.length} 个模型</span>`;
      sec.appendChild(fHead);

      famModels.forEach((mod) => {
        renderedModels += 1;
        const labels = mod.labels || [];
        const headerMatchesQuery = q && `${mod.name} ${mod.id} ${fam.title}`.toLowerCase().includes(q);
        const visibleLabels = q && !headerMatchesQuery
          ? labels.filter((l) => `#${l.id} ${l.id} ${l.zh} ${l.en} ${l.key}`.toLowerCase().includes(q))
          : labels;

        const isModelSelected = selectedIdsSet.has(mod.id);
        const subSet = selectedSubLabelsMap.get(mod.id);
        const selectedCount = isModelSelected
          ? (subSet && subSet.size > 0 ? subSet.size : labels.length)
          : 0;

        const card = document.createElement("div");
        card.className = "hf-model-card" + (isModelSelected ? " is-selected" : "");

        const mHead = document.createElement("div");
        mHead.className = "hf-model-head";

        const mLeft = document.createElement("div");
        mLeft.className = "hf-model-left";
        const mChk = document.createElement("input");
        mChk.type = "checkbox";
        mChk.className = "hr-checkbox";
        mChk.checked = isModelSelected && (!subSet || subSet.size === 0 || subSet.size === labels.length);
        mChk.indeterminate = isModelSelected && subSet && subSet.size > 0 && subSet.size < labels.length;
        mChk.addEventListener("change", () => {
          if (mChk.checked) {
            selectedIdsSet.add(mod.id);
            clearSelectedSubLabels(mod.id); // empty subSet => full model selected
          } else {
            selectedIdsSet.delete(mod.id);
            clearSelectedSubLabels(mod.id);
          }
          if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
          renderCurrent();
        });

        const statusCls = mod.installed ? "st-ok" : (mod.status_tier === "downloadable" ? "st-dl" : "st-slot");
        const statusTxt = mod.installed ? "已就绪" : (mod.status_tier === "downloadable" ? "可自动下载" : "社区槽位");
        const mTitle = document.createElement("div");
        mTitle.className = "hf-model-title-wrap";
        const provParts = [];
        if (mod.training_data) {
          provParts.push(`<span class="hf-prov-item"><b>来源/训练量：</b>${escHtml(mod.training_data)}</span>`);
        }
        if (mod.metrics) {
          provParts.push(`<span class="hf-prov-item"><b>指标：</b>${escHtml(mod.metrics)}</span>`);
        }
        mTitle.innerHTML = `
          <div class="hf-model-name">${escHtml(mod.name)} <span class="hf-id-tag">${escHtml(mod.id)}</span></div>
          <div class="hf-model-meta">
            <span class="hf-pill ${statusCls}">${statusTxt}</span>
            <span class="hf-pill st-dice" title="${escHtml(mod.benchmark_source || "")}">${fmtDiceBadge(mod)}</span>
            ${mod.cohort_tier ? `<span class="hf-pill">${escHtml(mod.cohort_tier)}</span>` : ""}
            <span class="hf-pill">共 ${labels.length} 类 · 已选 ${selectedCount} 类</span>
            <span class="hf-pill">≤${mod.vram_gb}GB 显存</span>
          </div>
          ${provParts.length ? `<div class="hf-model-provenance">${provParts.join('<span class="hf-prov-sep"> | </span>')}</div>` : ""}
        `;
        mLeft.append(mChk, mTitle);

        const mRight = document.createElement("div");
        mRight.className = "hf-model-actions";
        const btnAll = document.createElement("button");
        btnAll.type = "button";
        btnAll.className = "mini-pill";
        btnAll.textContent = "全选";
        btnAll.addEventListener("click", () => {
          selectedIdsSet.add(mod.id);
          clearSelectedSubLabels(mod.id);
          if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
          renderCurrent();
        });
        const btnClr = document.createElement("button");
        btnClr.type = "button";
        btnClr.className = "mini-pill";
        btnClr.textContent = "清空";
        btnClr.addEventListener("click", () => {
          selectedIdsSet.delete(mod.id);
          clearSelectedSubLabels(mod.id);
          if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
          renderCurrent();
        });
        mRight.append(btnAll, btnClr);
        mHead.append(mLeft, mRight);
        card.appendChild(mHead);

        // Flat grid of EVERY sub-label with numeric ID
        if (visibleLabels.length) {
          const grid = document.createElement("div");
          grid.className = "hf-chips-grid";
          visibleLabels.forEach((lbl) => {
            const chipChecked = isModelSelected && (!subSet || subSet.size === 0 || subSet.has(lbl.key));
            const isOverlap = chipChecked && overlapKeySet.has(`${mod.id}|${lbl.key}`);
            const chip = document.createElement("label");
            chip.className = "hf-chip" + (chipChecked ? " is-checked" : "") + (isOverlap ? " is-overlap" : "");
            chip.title = `#${lbl.id} ${lbl.zh} (${lbl.key}) — ${mod.name}`;

            const cInp = document.createElement("input");
            cInp.type = "checkbox";
            cInp.checked = chipChecked;
            cInp.addEventListener("change", () => {
              let cur = selectedSubLabelsMap.get(mod.id);
              if (isModelSelected && (!cur || cur.size === 0)) {
                // Transition from whole-model check -> explicit subset
                cur = new Set(labels.map((x) => x.key));
                selectedSubLabelsMap.set(mod.id, cur);
              } else if (!cur) {
                cur = new Set();
                selectedSubLabelsMap.set(mod.id, cur);
              }
              if (cInp.checked) {
                cur.add(lbl.key);
                selectedIdsSet.add(mod.id);
              } else {
                cur.delete(lbl.key);
                if (cur.size === 0) {
                  selectedSubLabelsMap.delete(mod.id);
                  selectedIdsSet.delete(mod.id);
                }
              }
              if (cur.size === labels.length) {
                selectedSubLabelsMap.delete(mod.id); // compact back to full-model state
              }
              if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
              renderCurrent();
            });

            const cId = document.createElement("span");
            cId.className = "hf-chip-id";
            cId.textContent = `#${lbl.id}`;
            const cName = document.createElement("span");
            cName.className = "hf-chip-name";
            cName.textContent = lbl.zh || lbl.en;
            chip.append(cInp, cId, cName);
            grid.appendChild(chip);
          });
          card.appendChild(grid);
        }

        sec.appendChild(card);
      });

      catalogEl.appendChild(sec);
    });

    if (!renderedModels) {
      catalogEl.innerHTML = `<div class="ls-empty">未找到匹配「${searchQuery}」的模型或子标签</div>`;
    }
  };

  // Bind 3 modality page tabs
  document.querySelectorAll("[data-home-mod]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-home-mod]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeModality = btn.dataset.homeMod || "ct";
      renderCurrent();
    });
  });

  if (searchEl) {
    searchEl.addEventListener("input", () => {
      searchQuery = searchEl.value || "";
      renderCurrent();
    });
  }
  if (onlyInstEl) {
    onlyInstEl.addEventListener("change", () => {
      onlyInstalled = Boolean(onlyInstEl.checked);
      renderCurrent();
    });
  }
  if (clearAllBtn) {
    clearAllBtn.addEventListener("click", () => {
      selectedIdsSet.forEach((id) => clearSelectedSubLabels(id));
      selectedIdsSet.clear();
      if (typeof onSelectionChange === "function") onSelectionChange(selectedIdsSet);
      renderCurrent();
    });
  }

  // Preload tab counts for all 3 modalities in background
  ["ct", "mri", "us"].forEach((m) => {
    fetchModalityCatalog(m).then((c) => {
      const el = document.getElementById(`tab-cnt-${m}`);
      if (el) el.textContent = `(${c.total_models}模型 · ${c.total_labels}标签)`;
    }).catch(() => {});
  });

  renderCurrent();
  return { refresh: renderCurrent };
}

// Legacy no-op export kept for compatibility if imported elsewhere
export function renderRegionalModalityCard() {}
