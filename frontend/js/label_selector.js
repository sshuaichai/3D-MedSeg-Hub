// Reusable Dynamic Sub-Label Checkbox Selector (Home + Workspace Step 2)
// Loads complete authoritative label maps on demand from GET /api/label-maps?model=<id>.
import { apiGet } from "./api.js";

const labelCache = new Map(); // modelId -> { model, version, count, labels }
export const selectedSubLabelsMap = new Map(); // modelId -> Set<key>

export function getSelectedSubLabels(modelId) {
  const s = selectedSubLabelsMap.get(String(modelId || ""));
  return s ? Array.from(s) : [];
}

export function clearSelectedSubLabels(modelId) {
  selectedSubLabelsMap.delete(String(modelId || ""));
}

export async function fetchModelLabels(modelId) {
  const id = String(modelId || "");
  if (labelCache.has(id)) return labelCache.get(id);
  const data = await apiGet(`/api/label-maps?model=${encodeURIComponent(id)}`);
  labelCache.set(id, data);
  return data;
}

/**
 * Mount a searchable, grouped checkbox selector for ANY model inside `containerEl`.
 */
export async function mountLabelSelector(containerEl, modelId, onChange) {
  if (!containerEl || !modelId) return;
  containerEl.innerHTML = `<div class="ls-empty">正在加载全部子标签...</div>`;
  let meta;
  try {
    meta = await fetchModelLabels(modelId);
  } catch (e) {
    containerEl.innerHTML = `<div class="ls-empty">子标签加载失败: ${e.message}</div>`;
    return;
  }
  const labels = meta.labels || [];
  if (!labels.length) {
    containerEl.innerHTML = `<div class="ls-empty">该模型为整体分割，无额外细分标签。</div>`;
    return;
  }

  let selSet = selectedSubLabelsMap.get(modelId);
  if (!selSet) {
    selSet = new Set();
    selectedSubLabelsMap.set(modelId, selSet);
  }

  // Group labels preserving backend category order
  const groups = new Map();
  labels.forEach((lbl) => {
    const gk = lbl.category || "other";
    if (!groups.has(gk)) groups.set(gk, { id: gk, zh: lbl.category_zh || "其他", items: [] });
    groups.get(gk).items.push(lbl);
  });

  const emit = () => {
    if (selSet.size === 0) selectedSubLabelsMap.delete(modelId);
    else selectedSubLabelsMap.set(modelId, selSet);
    if (typeof onChange === "function") onChange(Array.from(selSet), modelId);
  };

  let query = "";
  const root = document.createElement("div");
  root.className = "ls-root";

  const bar = document.createElement("div");
  bar.className = "ls-bar";
  const inp = document.createElement("input");
  inp.className = "ls-search";
  inp.placeholder = `搜索全部 ${labels.length} 个子标签...`;
  const btnAll = document.createElement("button");
  btnAll.type = "button";
  btnAll.className = "mini-pill";
  btnAll.textContent = "全选";
  const btnNone = document.createElement("button");
  btnNone.type = "button";
  btnNone.className = "mini-pill";
  btnNone.textContent = "清空";
  const countEl = document.createElement("span");
  countEl.className = "ls-count";
  bar.append(inp, btnAll, btnNone, countEl);

  const listWrap = document.createElement("div");
  listWrap.className = "ls-groups";
  root.append(bar, listWrap);
  containerEl.innerHTML = "";
  containerEl.appendChild(root);

  const updateCount = () => {
    countEl.textContent = selSet.size ? `已勾 ${selSet.size}/${labels.length}` : `默认全跑 (${labels.length})`;
  };

  const renderGroups = () => {
    listWrap.innerHTML = "";
    const q = query.trim().toLowerCase();
    let shown = 0;
    groups.forEach((grp) => {
      const items = q
        ? grp.items.filter((x) => `${x.zh} ${x.en} ${x.key}`.toLowerCase().includes(q))
        : grp.items;
      if (!items.length) return;
      shown += items.length;

      const det = document.createElement("details");
      det.className = "ls-group";
      det.open = groups.size <= 3 || !!q || items.some((x) => selSet.has(x.key));

      const sum = document.createElement("summary");
      const gChk = document.createElement("input");
      gChk.type = "checkbox";
      const nChecked = items.filter((x) => selSet.has(x.key)).length;
      gChk.checked = nChecked === items.length;
      gChk.indeterminate = nChecked > 0 && nChecked < items.length;
      gChk.addEventListener("click", (e) => e.stopPropagation());
      gChk.addEventListener("change", () => {
        if (gChk.checked) items.forEach((x) => selSet.add(x.key));
        else items.forEach((x) => selSet.delete(x.key));
        emit();
        updateCount();
        renderGroups();
      });

      const gTitle = document.createElement("span");
      gTitle.textContent = `${grp.zh} (${nChecked}/${items.length})`;
      sum.append(gChk, gTitle);

      const grid = document.createElement("div");
      grid.className = "ls-grid";
      items.forEach((item) => {
        const lab = document.createElement("label");
        lab.className = "ls-chip" + (selSet.has(item.key) ? " is-checked" : "");
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = selSet.has(item.key);
        chk.addEventListener("change", () => {
          if (chk.checked) selSet.add(item.key);
          else selSet.delete(item.key);
          lab.classList.toggle("is-checked", chk.checked);
          const cur = items.filter((x) => selSet.has(x.key)).length;
          gChk.checked = cur === items.length;
          gChk.indeterminate = cur > 0 && cur < items.length;
          gTitle.textContent = `${grp.zh} (${cur}/${items.length})`;
          emit();
          updateCount();
        });
        const txt = document.createElement("span");
        txt.textContent = item.zh || item.en;
        txt.title = `${item.zh} (${item.key})`;
        lab.append(chk, txt);
        grid.appendChild(lab);
      });

      det.append(sum, grid);
      listWrap.appendChild(det);
    });
    if (!shown) listWrap.innerHTML = `<div class="ls-empty">无匹配子标签</div>`;
    updateCount();
  };

  inp.addEventListener("input", () => { query = inp.value; renderGroups(); });
  btnAll.addEventListener("click", () => { labels.forEach((x) => selSet.add(x.key)); emit(); renderGroups(); });
  btnNone.addEventListener("click", () => { selSet.clear(); emit(); renderGroups(); });
  renderGroups();
}
