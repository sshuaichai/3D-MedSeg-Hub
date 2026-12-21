// Public Model Hub — Clean Single-Column List + Real 3D Preview + Live Async Download Tracking
import { apiGet, apiPost, pickOfflineZip, toast } from "./api.js";

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function previewForModel(m) {
  return m && typeof m.preview_url === "string" ? m.preview_url : "";
}

function previewCaption(m) {
  return (m && m.preview_caption) || "暂无该解剖部位公开样例，导入对应影像后自动实测渲染。";
}

export class ModelHubUI {
  constructor(onSelectModel, onAddToQueue, onModelsChanged) {
    this.onSelectModel = onSelectModel;
    this.onAddToQueue = onAddToQueue || (() => {});
    this.onModelsChanged = onModelsChanged || (async () => {});
    this.categories = [];
    this.models = [];
    this.activeCategory = "all";
    this.activeModelId = null;
    this.query = "";
    this.statusFilter = "all"; // all | installed
    this._dlPollTimer = null;
    this._activeJobId = "";
    this.bindEvents();
  }

  setData(categories, models) {
    if (Array.isArray(categories) && categories.length) {
      this.categories = categories;
    }
    this.models = models || [];
    if (!this.models.some((x) => x.id === this.activeModelId)) {
      const firstInstalled =
        this.models.find((m) => m.id === "ts_total" && m.installed) ||
        this.models.find((m) => m.installed) ||
        this.models[0];
      if (firstInstalled) this.activeModelId = firstInstalled.id;
    }
    this.renderChips();
    this.renderList();
  }

  renderChips() {
    const wrap = document.getElementById("model-chips");
    if (!wrap) return;
    wrap.innerHTML = "";

    const installedCount = this.models.filter((m) => m.installed).length;
    const readyChip = document.createElement("button");
    readyChip.type = "button";
    readyChip.className = "cat-chip" + (this.statusFilter === "installed" ? " active" : "");
    readyChip.textContent = `本地已就绪 (${installedCount})`;
    readyChip.addEventListener("click", () => {
      this.statusFilter = this.statusFilter === "installed" ? "all" : "installed";
      this.renderChips();
      this.renderList();
    });
    wrap.appendChild(readyChip);

    this.categories.forEach((cat) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cat-chip" + (this.statusFilter === "all" && cat.id === this.activeCategory ? " active" : "");
      btn.textContent = cat.label;
      btn.addEventListener("click", () => {
        this.statusFilter = "all";
        this.activeCategory = cat.id;
        this.renderChips();
        this.renderList();
      });
      wrap.appendChild(btn);
    });
  }

  getFiltered() {
    const q = this.query.trim().toLowerCase();
    return this.models.filter((m) => {
      if (this.statusFilter === "installed" && !m.installed) return false;
      if (this.statusFilter === "all" && this.activeCategory !== "all" && m.category !== this.activeCategory) return false;
      if (q) {
        const hay = `${m.name} ${m.id} ${m.description} ${(m.clinical_tags || []).join(" ")} ${m.modality} ${m.engine}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  renderPreview(m) {
    const box = document.getElementById("hub-preview");
    if (!box) return;
    if (!m) {
      box.innerHTML = `<div style="color:var(--text-muted);padding:20px;">请选择左侧模型查看真实三维渲染预览。</div>`;
      return;
    }
    const badgeCls = m.status_tier === "verified_ready" ? "badge-ready" : m.status_tier === "downloadable" ? "badge-dl" : "badge-custom";
    const statusText = m.status_tier === "community_custom" ? "无直连包 · 仅离线导入" : (m.status_label || "");
    const imgUrl = previewForModel(m);
    const caption = previewCaption(m);

    let actionHtml = `
      <button class="btn btn-primary btn-block" data-p-act="select">在工作台中使用此模型</button>
      <button class="btn btn-block" data-p-act="queue">+ 加入多模型分割队列</button>`;
    if (m.status_tier === "downloadable") {
      actionHtml = `
        <button class="btn btn-primary btn-block" data-p-act="download">下载官方公开权重</button>
        <button class="btn btn-block" data-p-act="select">选中此模型</button>
        <button class="btn btn-block" data-p-act="queue">+ 加入多模型分割队列</button>`;
    } else if (m.status_tier === "community_custom") {
      actionHtml = `
        <div style="font-size:11px;color:var(--text-muted);padding:6px 8px;border-radius:6px;background:var(--bg-input);border:1px solid var(--border-subtle);">
          该社区/挑战赛模型暂未提供免登录官方直连压缩包，请下载原站权重后通过下方按钮离线导入 <code>.segpkg/.zip</code>。
        </div>
        <button class="btn btn-primary btn-block" data-p-act="import">离线导入 .segpkg/.zip 权重包</button>
        <button class="btn btn-block" data-p-act="select">选中此插槽</button>`;
    }

    box.innerHTML = `
      <div class="preview-stage">
        ${imgUrl ? `<img src="${imgUrl}" alt="${m.name}" />` : `<div class="preview-unavailable"><b>暂无该部位公开样例</b><span style="margin-top:6px;">${m.modality || "CT"} · ${m.name}</span></div>`}
      </div>
      <div style="font-size:11px;color:var(--text-muted);line-height:1.4;">${caption}</div>
      <div>
        <div style="margin-bottom:6px;display:flex;gap:5px;flex-wrap:wrap;">
          <span class="mtag ${badgeCls}">${statusText}</span>
          ${m.cohort_tier ? `<span class="mtag badge-custom">${m.cohort_tier}</span>` : ""}
        </div>
        <h3 class="preview-title">${m.name}</h3>
      </div>
      <p class="preview-desc">${m.description || ""}</p>
      <div class="preview-kv">
        <div><span>引擎 / 子项目</span><b>${m.engine}</b></div>
        <div><span>模态</span><b>${m.modality || "CT"}</b></div>
        <div><span>分割结构数</span><b>${m.structures_count || 1}</b></div>
        <div><span>显存需求</span><b>${m.vram_gb || 4}–${m.recommended_vram_gb || m.vram_gb || 6} GB (≤8GB)</b></div>
        <div><span>任务标识</span><b>${m.task || "-"}</b></div>
        <div><span>开源协议</span><b>${m.license || "-"}</b></div>
      </div>
      <div class="bio-box" style="font-size:11.5px;line-height:1.55;">
        <div><b>训练数据：</b>${m.training_data || "未标注"}</div>
        <div style="margin-top:4px;"><b>验证集：</b>${m.validation_data || "未标注"}</div>
        <div style="margin-top:4px;"><b>实测指标：</b>${m.metrics || "上游未单列聚合 Dice"}</div>
        <div style="margin-top:4px;color:var(--text-secondary);"><b>训练日志与元数据：</b>${m.training_log || "上游推理包未附原始训练日志 txt"}</div>
      </div>
      <div style="display:flex;flex-direction:column;gap:7px;">${actionHtml}</div>
    `;

    box.querySelectorAll("[data-p-act]").forEach((btn) => {
      btn.addEventListener("click", () => this.handleAction(m, btn.dataset.pAct));
    });
  }

  _startSingleDownloadPolling(jobId, modelName) {
    clearInterval(this._dlPollTimer);
    this._activeJobId = jobId;
    const wrap = document.getElementById("hub-dl-all-wrap");
    const bar = document.getElementById("hub-dl-all-bar");
    const msg = document.getElementById("hub-dl-all-msg");
    if (wrap) wrap.style.display = "block";
    if (bar) bar.style.width = "5%";
    if (msg) msg.textContent = `正在下载 ${modelName}...`;

    this._dlPollTimer = setInterval(async () => {
      try {
        const { download: d } = await apiGet("/api/models/download/status");
        if (!d || (jobId && d.job_id && d.job_id !== jobId)) return;
        if (bar) bar.style.width = `${d.progress || 0}%`;
        if (msg) msg.textContent = d.message || `正在下载 ${modelName}...`;
        if (["completed", "failed", "cancelled"].includes(d.state)) {
          clearInterval(this._dlPollTimer);
          this._dlPollTimer = null;
          this._activeJobId = "";
          toast(d.message || `${modelName} 下载结束`, d.state === "failed");
          if (d.state === "completed") {
            await this.onModelsChanged();
          }
        }
      } catch (err) {
        clearInterval(this._dlPollTimer);
        this._dlPollTimer = null;
        toast(`下载状态轮询异常：${err.message}`, true);
      }
    }, 800);
  }

  async handleAction(m, act) {
    if (act === "select") {
      this.onSelectModel(m);
    } else if (act === "queue") {
      this.onAddToQueue(m);
    } else if (act === "download") {
      try {
        const res = await apiPost("/api/models/download", { model_id: m.id });
        toast(`已开始下载 ${m.name}（支持自动镜像回退与原子校验）...`);
        this._startSingleDownloadPolling(res.job_id || "", m.name);
      } catch (e) {
        toast(e.message, true);
      }
    } else if (act === "import") {
      const zp = await pickOfflineZip();
      if (!zp) return;
      try {
        const res = await apiPost("/api/models/import-offline", { zip_path: zp, engine: m.engine });
        toast(`已导入 ${res.files_extracted} 个权重文件！`);
        await this.onModelsChanged();
      } catch (e) {
        toast(e.message, true);
      }
    }
  }

  renderList() {
    const list = document.getElementById("model-list");
    if (!list) return;
    list.innerHTML = "";
    const filtered = this.getFiltered();

    if (!filtered.length) {
      list.innerHTML = `<div style="color:var(--text-secondary);padding:24px;">未找到匹配模型，请更换关键词或筛选分类。</div>`;
      this.renderPreview(null);
      return;
    }

    if (!filtered.some((x) => x.id === this.activeModelId)) {
      this.activeModelId = filtered[0].id;
    }

    filtered.forEach((m) => {
      const row = document.createElement("div");
      row.className = "model-row" + (m.id === this.activeModelId ? " active" : "");
      const badgeCls = m.status_tier === "verified_ready" ? "badge-ready" : m.status_tier === "downloadable" ? "badge-dl" : "badge-custom";
      const statusText = m.status_tier === "community_custom" ? "仅离线导入" : (m.status_label || "");
      const thumbUrl = previewForModel(m);

      const quickBtn = m.installed
        ? `<button class="btn btn-sm" data-act="queue" title="加入多模型叠加/分离队列">+队列</button><button class="btn btn-sm btn-primary" data-act="select">使用</button>`
        : m.status_tier === "downloadable"
          ? `<button class="btn btn-sm btn-primary" data-act="download">下载</button>`
          : `<button class="btn btn-sm" data-act="import" title="该社区模型无官方直连压缩包，支持离线导入 .segpkg/.zip">离线导入</button>`;

      const tdBrief = m.training_data ? `来源/训练：${m.training_data}` : "";
      const mtBrief = m.metrics ? `指标：${m.metrics}` : "";
      const provLine = [tdBrief, mtBrief].filter(Boolean).join(" · ");
      const provEsc = escHtml(provLine);

      row.innerHTML = `
        ${thumbUrl ? `<img class="model-thumb" src="${thumbUrl}" alt="" loading="lazy" />` : `<div class="model-thumb" style="display:flex;align-items:center;justify-content:center;font-size:10px;color:var(--text-muted);text-align:center;padding:4px;">${m.modality || "US"}<br/>无样例</div>`}
        <div class="model-row-body">
          <div class="model-row-title">${m.name}</div>
          <div class="model-row-sub">${m.description || ""}</div>
          ${provEsc ? `<div class="model-row-provenance" title="${provEsc}">${provEsc}</div>` : ""}
          <div class="model-row-meta">
            <span class="mtag ${badgeCls}">${statusText}</span>
            ${m.cohort_tier ? `<span class="mtag badge-custom">${m.cohort_tier}</span>` : ""}
            <span class="mtag">${m.modality || "CT"}</span>
            <span class="mtag">${m.structures_count || 1} 结构</span>
            <span class="mtag">${m.engine}</span>
          </div>
        </div>
        <div class="model-row-actions">
          ${quickBtn}
        </div>
      `;

      row.addEventListener("click", (e) => {
        if (e.target.closest("[data-act]")) return;
        this.activeModelId = m.id;
        list.querySelectorAll(".model-row").forEach((r) => r.classList.remove("active"));
        row.classList.add("active");
        this.renderPreview(m);
      });

      row.querySelectorAll("[data-act]").forEach((btn) => {
        btn.addEventListener("click", () => this.handleAction(m, btn.dataset.act));
      });
      list.appendChild(row);
    });

    const activeObj = filtered.find((x) => x.id === this.activeModelId) || filtered[0];
    this.renderPreview(activeObj);
  }

  bindEvents() {
    document.getElementById("model-search")?.addEventListener("input", (e) => {
      this.query = e.target.value;
      this.renderList();
    });
    document.getElementById("btn-hub-import")?.addEventListener("click", async () => {
      const zp = await pickOfflineZip();
      if (!zp) return;
      try {
        const res = await apiPost("/api/models/import-offline", { zip_path: zp });
        toast(`已离线导入至 ${res.target_dir}`);
        await this.onModelsChanged();
      } catch (e) {
        toast(e.message, true);
      }
    });
    document.getElementById("btn-hub-sync")?.addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/models/sync");
        toast(`已同步远程清单（${res.count} 个公开模型）`);
        await this.onModelsChanged();
      } catch (e) {
        toast(e.message, true);
      }
    });
    document.getElementById("btn-hub-dl-cancel")?.addEventListener("click", () => {
      apiPost("/api/models/download/cancel").catch(() => {});
    });
  }
}
