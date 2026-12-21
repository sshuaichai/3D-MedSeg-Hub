"""
Centralized, atomic, retry-resilient weight download & compliance guard utilities.

Guarantees:
- Streams to a unique sibling `.tmp_<pid>_<uuid>` file and installs atomically via `os.replace()`.
- Existing valid weights are never truncated or corrupted on network failure or cancellation.
- Retries transient errors with exponential backoff and falls back to configured `mirror_prefix`
  or trusted public mirrors (GitHub / HuggingFace) when direct origins time out.
- Never forwards credentials across origins.
- Enforces the private-model exclusion policy (`ribfrac_rib_fracture` / `Dataset1373_RFv1`).
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests

from engines.base import ProgressCallback, verify_file_sha256

FORBIDDEN_MODEL_IDS = frozenset({"ribfrac_rib_fracture"})
_FORBIDDEN_TOKENS = ("dataset1373", "rfv1")

_USER_AGENT = "3D-MedSeg-Hub/3.0 (+https://github.com/medseg-hub)"


def is_forbidden_model(entry: Dict[str, Any]) -> bool:
    """Return True if a registry entry references excluded private rib/fracture models."""
    mid = str(entry.get("id") or "").strip().lower()
    if mid in FORBIDDEN_MODEL_IDS:
        return True
    hay = " ".join(
        str(entry.get(k) or "")
        for k in ("id", "task", "expected_folder", "release_asset", "download_url")
    ).lower()
    return any(tok in hay for tok in _FORBIDDEN_TOKENS)


def build_candidate_urls(url: str, mirror_prefix: str = "") -> List[str]:
    """
    Build an ordered, deduplicated list of candidate URLs:
    1. User-configured `mirror_prefix` first (if provided)
    2. Original upstream URL
    3. Trusted public mirror fallbacks for GitHub & HuggingFace if direct fetch fails
    """
    u = (url or "").strip()
    if not u:
        return []
    mp = (mirror_prefix or "").strip()
    cands: List[str] = []
    if mp and u.startswith("https://"):
        if mp.endswith("/") or mp.endswith("="):
            cands.append(f"{mp}{u}")
        else:
            cands.append(f"{mp}/{u}")
    cands.append(u)

    if u.startswith("https://github.com/"):
        cands.append(f"https://gh-proxy.com/{u}")
        cands.append(f"https://mirror.ghproxy.com/{u}")
    elif u.startswith("https://huggingface.co/"):
        cands.append(u.replace("https://huggingface.co/", "https://hf-mirror.com/", 1))

    dedup: List[str] = []
    for c in cands:
        if c not in dedup:
            dedup.append(c)
    return dedup


class DownloadCancelledError(RuntimeError):
    """Raised when a user cancels an active weight download."""


def download_file_atomic(
    url: str,
    dst_path: Path,
    *,
    mirror_prefix: str = "",
    sha256: Optional[str] = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    pct_start: int = 5,
    pct_end: int = 90,
    timeout: int = 90,
    max_retries: int = 2,
    label: str = "",
) -> Path:
    """
    Download `url` to `dst_path` atomically with retry + mirror fallback.
    Leaves `dst_path` completely untouched if download fails or is cancelled.
    """
    dst_path = Path(dst_path).resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    candidates = build_candidate_urls(url, mirror_prefix=mirror_prefix)
    if not candidates:
        raise ValueError("下载地址为空")

    tag = label or dst_path.name
    last_err: Optional[Exception] = None

    for c_idx, cand_url in enumerate(candidates):
        for attempt in range(1, max_retries + 1):
            if cancel_check and cancel_check():
                raise DownloadCancelledError("下载已取消")

            tmp_path = dst_path.parent / f".tmp_{dst_path.name}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            try:
                if progress_cb:
                    src_note = "镜像" if c_idx > 0 or mirror_prefix else "直连"
                    progress_cb(pct_start, f"正在通过{src_note}拉取 {tag} (尝试 {attempt}/{max_retries})...")

                # Use a fresh session without ambient auth headers so no credentials leak across origins
                with requests.Session() as sess:
                    sess.headers.update({"User-Agent": _USER_AGENT})
                    with sess.get(cand_url, stream=True, timeout=(15, timeout), allow_redirects=True) as resp:
                        resp.raise_for_status()
                        total = int(resp.headers.get("content-length", 0) or 0)
                        done = 0
                        with open(tmp_path, "wb") as f:
                            for chunk in resp.iter_content(chunk_size=1024 * 256):
                                if cancel_check and cancel_check():
                                    raise DownloadCancelledError("下载已取消")
                                if not chunk:
                                    continue
                                f.write(chunk)
                                done += len(chunk)
                                if progress_cb and total > 0:
                                    span = max(1, pct_end - pct_start)
                                    pct = min(pct_end, int(pct_start + span * done / total))
                                    progress_cb(
                                        pct,
                                        f"下载 {tag}: {done / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB",
                                    )

                if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                    raise IOError(f"下载结果为空文件: {cand_url}")

                if sha256 and not verify_file_sha256(tmp_path, sha256):
                    raise ValueError(f"权重文件 SHA-256 校验失败: {tag}")

                os.replace(tmp_path, dst_path)
                return dst_path
            except DownloadCancelledError:
                tmp_path.unlink(missing_ok=True)
                raise
            except Exception as exc:
                tmp_path.unlink(missing_ok=True)
                last_err = exc
                if attempt < max_retries:
                    time.sleep(min(4.0, 1.5 * attempt))

    raise RuntimeError(f"下载 {tag} 失败（已尝试 {len(candidates)} 个源）：{last_err}")
