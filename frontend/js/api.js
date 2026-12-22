// Unified API + Non-Blocking QWebChannel Native Bridge adapter
let nativeBridge = null;
const pendingPicks = new Map();
let pickSeq = 0;

export function initBridge() {
  return new Promise((resolve) => {
    if (nativeBridge) {
      resolve(nativeBridge);
      return;
    }
    if (window.qt && window.qt.webChannelTransport && typeof QWebChannel !== "undefined") {
      new QWebChannel(window.qt.webChannelTransport, (channel) => {
        nativeBridge = channel.objects.medsegBridge || null;
        window.medsegBridge = nativeBridge;
        if (nativeBridge && nativeBridge.picked) {
          nativeBridge.picked.connect((reqId, path) => {
            const done = pendingPicks.get(String(reqId));
            if (done) {
              pendingPicks.delete(String(reqId));
              done(path || "");
            }
          });
        }
        resolve(nativeBridge);
      });
    } else {
      resolve(null);
    }
  });
}

function requestPick(kind) {
  if (!nativeBridge || typeof nativeBridge.pick !== "function") {
    toast("桌面文件选择器未就绪，请通过独立窗口启动，或直接拖入文件/文件夹。", true);
    return Promise.resolve("");
  }
  const reqId = `pick_${Date.now()}_${++pickSeq}`;
  return new Promise((resolve) => {
    pendingPicks.set(reqId, resolve);
    nativeBridge.pick(reqId, kind);
  });
}

export function pickImageFile() { return requestPick("image"); }
export function pickMaskFile() { return requestPick("mask"); }
export function pickDicomDir() { return requestPick("dicom"); }
export function pickBatchFolder() { return requestPick("batch"); }
export function pickOutputDir() { return requestPick("output"); }
export function pickOfflineZip() { return requestPick("zip"); }
export async function pickMultiFiles() {
  const raw = await requestPick("multi_files");
  if (!raw) return [];
  try {
    const arr = JSON.parse(raw);
    return Array.isArray(arr) ? arr : [String(raw)];
  } catch {
    return [String(raw)];
  }
}

export function openLocalPath(path) {
  if (!path) return;
  if (nativeBridge && nativeBridge.openLocalPath) {
    nativeBridge.openLocalPath(path);
  } else {
    window.open(`/api/files?path=${encodeURIComponent(path)}`, "_blank");
  }
}

export function openFolder(path) {
  if (!path) return;
  if (nativeBridge && nativeBridge.openFolder) {
    nativeBridge.openFolder(path);
  }
}

export function quitForUpdate(attemptId = 0) {
  if (nativeBridge && typeof nativeBridge.quitForUpdate === "function") {
    nativeBridge.quitForUpdate(Number(attemptId) || 0);
    return true;
  }
  return false;
}

export async function apiGet(url, timeoutMs = 15000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(url, { cache: "no-store", signal: ctrl.signal });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
    return data;
  } catch (e) {
    if (e.name === "AbortError") throw new Error("请求超时，请检查路径或稍后重试");
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

export async function apiPost(url, payload = {}, timeoutMs = 20000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
    return data;
  } catch (e) {
    if (e.name === "AbortError") throw new Error("操作超时，已自动中止以防界面卡死");
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

export function toast(msg, isErr = false) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = msg;
  el.className = "toast show" + (isErr ? " error" : "");
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => { el.className = "toast"; }, 3800);
}
