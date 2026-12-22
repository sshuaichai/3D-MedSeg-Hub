"""
Secure In-App Software Auto-Updater for 3D MedSeg Hub (Windows x64).

Security & concurrency guarantees:
- Queries official GitHub Releases API (`https://api.github.com/repos/<owner>/<repo>/releases`)
  and selects strictly non-draft, non-prerelease SemVer releases (`vX.Y.Z`) carrying BOTH
  exact-matching `3D-MedSeg-Hub-Setup-vX.Y.Z-Win64.exe` and `<asset>.sha256` sidecar.
- Enforces HTTPS + trusted GitHub hosts for API, `.sha256`, and `release_url` (with strict
  redirect host validation; third-party mirrors are NEVER trusted for checksums).
- Re-entrant lock + private `_snapshot_locked()` prevents any lock re-entry deadlock.
- Constant-time SHA-256 verification (`hmac.compare_digest`) on download, cached reuse,
  and pre-execution under a Win32 non-write-sharing file handle (`FILE_SHARE_READ` only)
  to prevent local TOCTOU replacement between final hashing and `subprocess.Popen`.
- Atomic `applying` state prevents duplicate concurrent launches and cooperates with
  the server's job admission lock so upgrades never interrupt active segmentation/downloads.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$", re.IGNORECASE)
_SHA256_HEX_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")

_TRUSTED_GITHUB_HOSTS = {
    "api.github.com",
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "raw.githubusercontent.com",
}


def parse_semver(raw: Any) -> Tuple[int, int, int]:
    s = str(raw or "").strip()
    m = _SEMVER_RE.match(s)
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def format_version(ver: Tuple[int, int, int]) -> str:
    return f"{ver[0]}.{ver[1]}.{ver[2]}"


def expected_installer_name(ver: Tuple[int, int, int]) -> str:
    return f"3D-MedSeg-Hub-Setup-v{format_version(ver)}-Win64.exe"


def is_trusted_github_url(url: str) -> bool:
    try:
        u = urllib.parse.urlparse(str(url or "").strip())
        if u.scheme.lower() != "https":
            return False
        host = (u.hostname or "").lower()
        return host in _TRUSTED_GITHUB_HOSTS or host.endswith(".githubusercontent.com")
    except Exception:
        return False


def parse_sha256_text(text: str) -> Optional[str]:
    m = _SHA256_HEX_RE.search(str(text or ""))
    return m.group(1).lower() if m else None


def sha256_file(path: Path, cancel_event: Optional[threading.Event] = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("用户已取消更新校验")
            h.update(chunk)
    return h.hexdigest().lower()


def _acquire_win32_read_only_lock(path: Path) -> Optional[int]:
    """
    Open `path` on Windows with `GENERIC_READ` and `FILE_SHARE_READ` ONLY (no write or delete sharing).
    While held open, the Windows kernel forbids ANY other process from modifying, truncating,
    renaming, or deleting the file — closing the TOCTOU window between final SHA-256 verification
    and `subprocess.Popen` (PE image loader opens with `FILE_SHARE_READ`, which succeeds cleanly).
    """
    if os.name != "nt":
        return None
    import ctypes

    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 0x00000001
    OPEN_EXISTING = 3
    FILE_ATTRIBUTE_NORMAL = 0x80
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    k32.CreateFileW.restype = ctypes.c_void_p
    handle = k32.CreateFileW(str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
    if not handle or handle == INVALID_HANDLE_VALUE:
        err = ctypes.get_last_error()
        raise OSError(err, f"无法锁定待执行安装包（可能被其他程序占用，winerr={err}）")
    return int(handle)


def _release_win32_handle(handle: Optional[int]) -> None:
    if os.name != "nt" or not handle:
        return
    try:
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_bool
        k32.CloseHandle(ctypes.c_void_p(handle))
    except Exception:
        pass


class _StrictHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Ensure redirects stay on HTTPS (and trusted GitHub hosts when strict_github=True)."""

    def __init__(self, strict_github: bool = True):
        super().__init__()
        self._strict_github = strict_github

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        u = urllib.parse.urlparse(target)
        if u.scheme.lower() != "https":
            raise urllib.error.URLError(f"Blocked non-HTTPS redirect: {target}")
        if self._strict_github and not is_trusted_github_url(target):
            raise urllib.error.URLError(f"Blocked untrusted redirect host: {u.hostname}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_https(url: str, timeout: float = 15.0, strict_github: bool = True, headers: Optional[Dict[str, str]] = None):
    u = urllib.parse.urlparse(url)
    if u.scheme.lower() != "https":
        raise ValueError(f"仅允许 HTTPS 更新链接: {url}")
    if strict_github and not is_trusted_github_url(url):
        raise ValueError(f"拒绝不受信任的更新源域名: {u.hostname}")
    hdrs = {"User-Agent": "3D-MedSeg-Hub-Updater/3.1", "Accept": "application/vnd.github+json"}
    if headers:
        hdrs.update(headers)
    opener = urllib.request.build_opener(_StrictHttpsRedirectHandler(strict_github=strict_github))
    req = urllib.request.Request(url, headers=hdrs)
    return opener.open(req, timeout=timeout)


def select_latest_software_release(
    releases: List[Dict[str, Any]],
    owner: str = "sshuaichai",
    repo: str = "3D-MedSeg-Hub",
) -> Optional[Dict[str, Any]]:
    """
    Pick the highest SemVer non-draft, non-prerelease software release that provides BOTH:
      1) exact tag-matched installer `3D-MedSeg-Hub-Setup-vX.Y.Z-Win64.exe`, AND
      2) exact paired checksum sidecar `3D-MedSeg-Hub-Setup-vX.Y.Z-Win64.exe.sha256`.
    """
    best_ver = (0, 0, 0)
    best_item: Optional[Dict[str, Any]] = None
    for rel in releases or []:
        if not isinstance(rel, dict):
            continue
        if rel.get("draft") or rel.get("prerelease"):
            continue
        tag = str(rel.get("tag_name") or "").strip()
        if not tag.lower().startswith("v"):
            continue
        ver = parse_semver(tag)
        if ver == (0, 0, 0):
            continue
        want_exe = expected_installer_name(ver).lower()
        want_sha = f"{want_exe}.sha256"
        assets = rel.get("assets") or []
        exe_asset = None
        sha_asset = None
        for a in assets:
            if not isinstance(a, dict):
                continue
            name = str(a.get("name") or "").strip()
            nl = name.lower()
            if nl == want_exe:
                exe_asset = a
            elif nl == want_sha:
                sha_asset = a
        if exe_asset is None or sha_asset is None:
            continue
        exe_url = str(exe_asset.get("browser_download_url") or "").strip()
        sha_url = str(sha_asset.get("browser_download_url") or "").strip()
        if not is_trusted_github_url(exe_url) or not is_trusted_github_url(sha_url):
            continue
        raw_html = str(rel.get("html_url") or "").strip()
        canonical_url = f"https://github.com/{owner}/{repo}/releases/tag/{urllib.parse.quote(tag)}"
        safe_rel_url = raw_html if is_trusted_github_url(raw_html) else canonical_url
        if ver > best_ver:
            best_ver = ver
            best_item = {
                "tag_name": tag,
                "version": format_version(ver),
                "version_tuple": ver,
                "release_name": str(rel.get("name") or tag).strip(),
                "release_url": safe_rel_url,
                "release_notes": str(rel.get("body") or "").strip()[:2400],
                "published_at": str(rel.get("published_at") or "").strip(),
                "asset_name": str(exe_asset.get("name") or "").strip(),
                "asset_size_bytes": int(exe_asset.get("size") or 0),
                "asset_size_mb": round(int(exe_asset.get("size") or 0) / (1024 * 1024), 1),
                "download_url": exe_url,
                "sha256_url": sha_url,
            }
    return best_item


class AppUpdater:
    """Thread-safe in-app software update checker, verifier, and Inno Setup launcher."""

    def __init__(self, project_root: Path, data_root: Path, app_config: Dict[str, Any]):
        self.project_root = Path(project_root).resolve()
        self.data_root = Path(data_root).resolve()
        self.app_config = app_config
        self.updates_dir = (self.data_root / "cache" / "updates").resolve()
        self.updates_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._cancel_event = threading.Event()
        self._dl_thread: Optional[threading.Thread] = None
        self._last_check_ts: float = 0.0
        self._check_cooldown_sec: float = 600.0
        self._state: Dict[str, Any] = {
            "current_version": str(app_config.get("version") or "3.1.0").strip(),
            "check_state": "idle",  # idle | checking | checked | error
            "has_update": False,
            "latest_version": "",
            "tag_name": "",
            "release_name": "",
            "release_url": "",
            "release_notes": "",
            "published_at": "",
            "asset_name": "",
            "asset_size_bytes": 0,
            "asset_size_mb": 0.0,
            "download_url": "",
            "sha256_url": "",
            "expected_sha256": "",
            "download_state": "idle",  # idle | downloading | verifying | ready | applying | error | cancelled
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "progress": 0,
            "speed_mbps": 0.0,
            "message": "",
            "error": "",
            "ready_version": "",
            "ready_asset_name": "",
            "ready_installer_path": "",
            "verified_sha256": "",
            "is_frozen": bool(getattr(sys, "frozen", False)),
            "is_windows": os.name == "nt",
            "install_dir": str(self.project_root),
            "checked_at": 0.0,
        }

    def _snapshot_locked(self) -> Dict[str, Any]:
        snap = dict(self._state)
        snap["can_auto_apply"] = bool(
            snap["is_windows"]
            and snap["has_update"]
            and snap["download_state"] == "ready"
            and snap["ready_version"] == snap["latest_version"]
            and snap["ready_asset_name"] == snap["asset_name"]
            and snap["ready_installer_path"]
            and Path(snap["ready_installer_path"]).is_file()
            and bool(snap["expected_sha256"])
        )
        return snap

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def _reset_download_locked(self) -> None:
        self._state.update({
            "download_state": "idle",
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "progress": 0,
            "speed_mbps": 0.0,
            "expected_sha256": "",
            "ready_version": "",
            "ready_asset_name": "",
            "ready_installer_path": "",
            "verified_sha256": "",
        })

    def _repo_slug(self) -> Tuple[str, str]:
        owner = str(self.app_config.get("github_owner") or "sshuaichai").strip()
        repo = str(self.app_config.get("github_repo") or "3D-MedSeg-Hub").strip()
        return owner, repo

    def _mirror_prefix(self) -> str:
        raw = str(self.app_config.get("mirror_prefix") or "").strip()
        if raw and raw.lower().startswith("https://"):
            return raw.rstrip("/") + "/"
        return ""

    def check_for_updates(self, force: bool = False, timeout: float = 12.0) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            if not force and self._last_check_ts > 0 and (now - self._last_check_ts) < self._check_cooldown_sec:
                return self._snapshot_locked()
            if self._state["check_state"] == "checking":
                return self._snapshot_locked()
            if self._state["download_state"] in ("downloading", "verifying", "applying"):
                return self._snapshot_locked()
            self._state["check_state"] = "checking"
            self._state["error"] = ""
            cur_ver_str = str(self.app_config.get("version") or self._state["current_version"]).strip()
            self._state["current_version"] = cur_ver_str

        owner, repo = self._repo_slug()
        api_url = f"https://api.github.com/repos/{owner}/{repo}/releases?per_page=15"
        try:
            with _open_https(api_url, timeout=timeout, strict_github=True) as resp:
                releases = json.loads(resp.read().decode("utf-8", errors="replace"))
            if not isinstance(releases, list):
                raise ValueError("GitHub Releases API 返回格式异常")
            best = select_latest_software_release(releases, owner=owner, repo=repo)
            cur_t = parse_semver(cur_ver_str)
            with self._lock:
                self._last_check_ts = time.time()
                self._state["checked_at"] = self._last_check_ts
                self._state["check_state"] = "checked"
                busy_dl = self._state["download_state"] in ("downloading", "verifying", "applying")
                if best is None:
                    self._state["has_update"] = False
                    if not busy_dl:
                        self._reset_download_locked()
                    self._state["message"] = f"当前版本 v{cur_ver_str} 已是最新（未发现新的软件安装包发布）"
                else:
                    has_upd = best["version_tuple"] > cur_t
                    changed_target = (
                        best["version"] != self._state["ready_version"]
                        or best["asset_name"] != self._state["ready_asset_name"]
                        or not has_upd
                    )
                    if changed_target and not busy_dl:
                        self._reset_download_locked()
                    self._state["has_update"] = has_upd
                    self._state["latest_version"] = best["version"]
                    self._state["tag_name"] = best["tag_name"]
                    self._state["release_name"] = best["release_name"]
                    self._state["release_url"] = best["release_url"]
                    self._state["release_notes"] = best["release_notes"]
                    self._state["published_at"] = best["published_at"]
                    self._state["asset_name"] = best["asset_name"]
                    self._state["asset_size_bytes"] = best["asset_size_bytes"]
                    self._state["asset_size_mb"] = best["asset_size_mb"]
                    self._state["download_url"] = best["download_url"]
                    self._state["sha256_url"] = best["sha256_url"]
                    if has_upd:
                        if not busy_dl and self._state["download_state"] != "ready":
                            self._state["message"] = f"发现新版本 v{best['version']}（当前 v{cur_ver_str}），支持页内校验并一键覆盖升级"
                    else:
                        self._state["message"] = f"当前已是最新版本 v{cur_ver_str}"
                return self._snapshot_locked()
        except Exception as exc:
            with self._lock:
                self._state["check_state"] = "error"
                self._state["error"] = str(exc)
                self._state["message"] = f"检查更新失败（离线或网络受限）：{exc}"
                return self._snapshot_locked()

    def start_download(self) -> Dict[str, Any]:
        with self._lock:
            if self._state["download_state"] in ("downloading", "verifying", "applying"):
                return self._snapshot_locked()
            if not self._state["has_update"] or not self._state["download_url"] or not self._state["sha256_url"]:
                raise RuntimeError("当前没有可下载的新版本，请先点击「检查更新」。")
            target_ver = self._state["latest_version"]
            asset_name = self._state["asset_name"]
            if asset_name.lower() != expected_installer_name(parse_semver(target_ver)).lower():
                raise RuntimeError(f"安装包文件名与目标版本 v{target_ver} 不一致：{asset_name}")
            dl_url = self._state["download_url"]
            sha_url = self._state["sha256_url"]
            expected_bytes = int(self._state["asset_size_bytes"] or 0)
            self._cancel_event.clear()
            self._state.update({
                "download_state": "downloading",
                "downloaded_bytes": 0,
                "total_bytes": expected_bytes,
                "progress": 0,
                "speed_mbps": 0.0,
                "error": "",
                "ready_version": "",
                "ready_asset_name": "",
                "ready_installer_path": "",
                "verified_sha256": "",
                "message": f"正在从 GitHub 官方源获取 SHA-256 校验值与安装包 {asset_name}...",
            })
            snap = self._snapshot_locked()

        def _worker() -> None:
            part_p = self.updates_dir / f"{asset_name}.part"
            final_p = self.updates_dir / asset_name
            try:
                if self._cancel_event.is_set():
                    raise InterruptedError("用户已取消更新下载")

                # 1. ALWAYS fetch official .sha256 strictly from trusted GitHub (never from a third-party mirror!)
                with _open_https(sha_url, timeout=20.0, strict_github=True) as sr:
                    sha_text = sr.read(4096).decode("utf-8", errors="replace")
                expected_sha = parse_sha256_text(sha_text)
                if not expected_sha:
                    raise RuntimeError("官方 .sha256 校验文件格式无效，出于安全原因已中止下载。")
                if self._cancel_event.is_set():
                    raise InterruptedError("用户已取消更新下载")
                with self._lock:
                    self._state["expected_sha256"] = expected_sha

                # Fast-path: reuse cached installer ONLY if SHA-256 matches AND not cancelled
                if final_p.is_file():
                    with self._lock:
                        self._state["download_state"] = "verifying"
                        self._state["message"] = "检测到本地已有同版本安装包缓存，正在验证 SHA-256..."
                    cached_sha = sha256_file(final_p, cancel_event=self._cancel_event)
                    if hmac.compare_digest(cached_sha, expected_sha):
                        sz = final_p.stat().st_size
                        with self._lock:
                            if self._cancel_event.is_set():
                                raise InterruptedError("用户已取消更新下载")
                            self._state.update({
                                "download_state": "ready",
                                "downloaded_bytes": sz,
                                "total_bytes": sz,
                                "progress": 100,
                                "ready_version": target_ver,
                                "ready_asset_name": asset_name,
                                "ready_installer_path": str(final_p),
                                "verified_sha256": expected_sha,
                                "message": f"安装包已就绪并通过 SHA-256 校验（{expected_sha[:12]}...），可一键升级。",
                            })
                        return
                    final_p.unlink(missing_ok=True)

                # 2. Stream download installer (direct GitHub first; optional HTTPS mirror fallback if configured)
                candidates: List[Tuple[str, bool]] = [(dl_url, True)]
                mp = self._mirror_prefix()
                if mp:
                    candidates.append((mp + dl_url, False))

                last_err: Optional[Exception] = None
                downloaded_ok = False
                for cand_url, strict_gh in candidates:
                    if self._cancel_event.is_set():
                        raise InterruptedError("用户已取消更新下载")
                    part_p.unlink(missing_ok=True)
                    try:
                        with _open_https(cand_url, timeout=30.0, strict_github=strict_gh) as resp:
                            clen = int(resp.headers.get("Content-Length") or expected_bytes or 0)
                            t0 = time.time()
                            done = 0
                            hasher = hashlib.sha256()
                            with open(part_p, "wb") as out_f:
                                while True:
                                    if self._cancel_event.is_set():
                                        raise InterruptedError("用户已取消更新下载")
                                    chunk = resp.read(256 * 1024)
                                    if not chunk:
                                        break
                                    out_f.write(chunk)
                                    hasher.update(chunk)
                                    done += len(chunk)
                                    dt = max(time.time() - t0, 0.05)
                                    spd = round((done / (1024 * 1024)) / dt, 2)
                                    pct = int(min(99, round((done / clen) * 100))) if clen > 0 else 0
                                    with self._lock:
                                        self._state.update({
                                            "download_state": "downloading",
                                            "downloaded_bytes": done,
                                            "total_bytes": clen,
                                            "progress": pct,
                                            "speed_mbps": spd,
                                            "message": f"正在下载 {asset_name}：{done / (1024 * 1024):.1f} / {max(clen, done) / (1024 * 1024):.1f} MB ({spd:.1f} MB/s)",
                                        })
                        # 3. Verify SHA-256 strictly before promoting .part -> .exe
                        if self._cancel_event.is_set():
                            raise InterruptedError("用户已取消更新下载")
                        with self._lock:
                            self._state["download_state"] = "verifying"
                            self._state["progress"] = 99
                            self._state["message"] = "下载完成，正在执行 SHA-256 完整性校验..."
                        actual_sha = hasher.hexdigest().lower()
                        if not hmac.compare_digest(actual_sha, expected_sha):
                            part_p.unlink(missing_ok=True)
                            raise RuntimeError(
                                f"SHA-256 校验不匹配！期望 {expected_sha[:16]}...，实得 {actual_sha[:16]}...，已自动删除损坏文件。"
                            )
                        with self._lock:
                            if self._cancel_event.is_set():
                                raise InterruptedError("用户已取消更新下载")
                            os.replace(str(part_p), str(final_p))
                            downloaded_ok = True
                            self._state.update({
                                "download_state": "ready",
                                "progress": 100,
                                "ready_version": target_ver,
                                "ready_asset_name": asset_name,
                                "ready_installer_path": str(final_p),
                                "verified_sha256": actual_sha,
                                "message": f"校验通过（SHA-256: {actual_sha[:12]}...），点击「立即覆盖升级并重启」完成更新。",
                            })
                        break
                    except InterruptedError:
                        part_p.unlink(missing_ok=True)
                        raise
                    except Exception as exc:
                        part_p.unlink(missing_ok=True)
                        last_err = exc
                        continue

                if not downloaded_ok:
                    raise last_err or RuntimeError("下载安装包失败")
            except InterruptedError:
                part_p.unlink(missing_ok=True)
                with self._lock:
                    self._state.update({
                        "download_state": "cancelled",
                        "progress": 0,
                        "speed_mbps": 0.0,
                        "ready_version": "",
                        "ready_asset_name": "",
                        "ready_installer_path": "",
                        "verified_sha256": "",
                        "message": "已取消软件更新下载。",
                    })
            except Exception as exc:
                part_p.unlink(missing_ok=True)
                with self._lock:
                    self._state.update({
                        "download_state": "error",
                        "error": str(exc),
                        "ready_version": "",
                        "ready_asset_name": "",
                        "ready_installer_path": "",
                        "verified_sha256": "",
                        "message": f"更新下载失败：{exc}",
                    })

        t = threading.Thread(target=_worker, name="app_updater_download", daemon=True)
        self._dl_thread = t
        t.start()
        return snap

    def cancel_download(self) -> Dict[str, Any]:
        self._cancel_event.set()
        with self._lock:
            if self._state["download_state"] in ("downloading", "verifying"):
                self._state["message"] = "正在取消下载..."
            return self._snapshot_locked()

    def apply_update(
        self,
        active_job_reason_fn: Optional[Callable[[], Optional[str]]] = None,
        on_installer_exit: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """
        Atomically transition to `applying`, lock the installer file non-write-shared on Windows
        while performing final SHA-256 verification and `subprocess.Popen` (eliminating TOCTOU),
        and launch Inno Setup into the current installation directory.
        """
        if os.name != "nt":
            raise RuntimeError("自动安装升级仅支持 Windows 64-bit。")
        if active_job_reason_fn is not None:
            busy_reason = active_job_reason_fn()
            if busy_reason:
                raise RuntimeError(busy_reason)

        with self._lock:
            if self._state["check_state"] == "checking":
                raise RuntimeError("正在检查最新版本，请等待检查完成后再执行升级。")
            if self._state["download_state"] == "applying":
                raise RuntimeError("更新安装程序已在启动中，请勿重复点击。")
            if self._state["download_state"] != "ready":
                raise RuntimeError("安装包尚未完成下载与校验，请先下载新版本。")
            if (
                not self._state["has_update"]
                or self._state["ready_version"] != self._state["latest_version"]
                or self._state["ready_asset_name"] != self._state["asset_name"]
            ):
                self._reset_download_locked()
                raise RuntimeError("检测到远程版本已更新，请重新下载最新安装包。")
            inst_raw = str(self._state["ready_installer_path"] or "")
            expected_sha = str(self._state["expected_sha256"] or "").lower()
            is_frozen = bool(self._state["is_frozen"])
            self._state["download_state"] = "applying"
            self._state["message"] = "正在锁定安装包并执行启动前最终 SHA-256 校验..."

        lock_handle: Optional[int] = None
        launched = False
        try:
            inst_p = Path(inst_raw).resolve()
            try:
                common = os.path.commonpath([str(self.updates_dir), str(inst_p)])
            except Exception:
                common = ""
            if common != str(self.updates_dir) or not inst_p.is_file():
                raise RuntimeError("待安装的更新文件不存在或路径异常，请重新下载。")

            # Kernel-enforced non-write/non-delete sharing lock across final hash + Popen launch!
            lock_handle = _acquire_win32_read_only_lock(inst_p)
            if not expected_sha or not hmac.compare_digest(sha256_file(inst_p), expected_sha):
                raise RuntimeError("安装前二次 SHA-256 校验失败，已阻止执行！请重新下载。")

            if is_frozen:
                # Rely solely on Inno Setup `[Run] skipifnotsilent runasoriginaluser` for single clean relaunch
                # (RestartApplications=no prevents Windows Restart Manager double-launch conflicts).
                cmd = [
                    str(inst_p),
                    "/SILENT",
                    "/SUPPRESSMSGBOXES",
                    "/NORESTART",
                    "/CLOSEAPPLICATIONS",
                    f"/DIR={self.project_root}",
                ]
                should_quit = True
                msg = "已启动安装程序覆盖升级，本窗口即将自动退出并在升级完成后重新打开新版 3D MedSeg Hub。"
            else:
                cmd = [str(inst_p)]
                should_quit = False
                msg = "当前为源码运行模式，已为您打开交互式安装向导（不会覆盖源码目录）。"

            creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            proc = subprocess.Popen(cmd, cwd=str(self.updates_dir), close_fds=True, creationflags=creationflags)
            launched = True

            # Recovery watcher: if the installer exits while this app is still alive (e.g. user cancelled UAC
            # or shutdown response was lost), automatically unlock `applying` state and job admission.
            def _watch_proc(p_obj=proc, expected_path=inst_raw, cb=on_installer_exit) -> None:
                try:
                    p_obj.wait()
                except Exception:
                    pass
                with self._lock:
                    if self._state["download_state"] == "applying":
                        self._state["download_state"] = "ready" if Path(expected_path).is_file() else "idle"
                        self._state["message"] = "安装程序已结束，可重新点击升级或继续使用当前版本。"
                if cb is not None:
                    try:
                        cb()
                    except Exception:
                        pass

            if is_frozen:
                threading.Thread(target=_watch_proc, name="app_updater_proc_watch", daemon=True).start()
            return {"ok": True, "launching": True, "should_quit": should_quit, "message": msg, "installer": str(inst_p)}
        finally:
            _release_win32_handle(lock_handle)
            with self._lock:
                if not launched:
                    self._state["download_state"] = "ready" if Path(inst_raw).is_file() else "idle"
                elif not is_frozen:
                    self._state["download_state"] = "ready"
