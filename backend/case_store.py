"""
Persistent SQLite Case Archive & Batch Queue Store for 3D MedSeg Hub.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


class CaseStore:
    """Manages persistent clinical segmentation records and batch queue items in SQLite."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    patient_id TEXT,
                    study_date TEXT,
                    modality TEXT,
                    input_path TEXT NOT NULL,
                    input_name TEXT,
                    engine TEXT NOT NULL,
                    model_id TEXT,
                    task TEXT NOT NULL,
                    status TEXT NOT NULL,
                    elapsed_sec REAL,
                    num_structures INTEGER DEFAULT 0,
                    output_dir TEXT,
                    working_input TEXT,
                    primary_mask_path TEXT,
                    excel_path TEXT,
                    html_report_path TEXT,
                    mesh_dir TEXT,
                    summary_json TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS batch_queue (
                    item_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    input_path TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    task TEXT NOT NULL,
                    params_json TEXT,
                    status TEXT NOT NULL,
                    case_id TEXT,
                    error_msg TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_case(self, record: Dict[str, Any]) -> str:
        case_id = str(record.get("case_id") or f"case_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}")
        created_at = str(record.get("created_at") or datetime.now().isoformat(timespec="seconds"))
        summary_json = record.get("summary_json")
        if not isinstance(summary_json, str):
            summary_json = json.dumps(record.get("summary") or {}, ensure_ascii=False)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cases (
                    case_id, created_at, patient_id, study_date, modality,
                    input_path, input_name, engine, model_id, task, status,
                    elapsed_sec, num_structures, output_dir, working_input,
                    primary_mask_path, excel_path, html_report_path, mesh_dir, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    created_at,
                    record.get("patient_id") or "",
                    record.get("study_date") or "",
                    record.get("modality") or "CT",
                    str(record.get("input_path") or ""),
                    record.get("input_name") or Path(str(record.get("input_path") or "case")).name,
                    str(record.get("engine") or ""),
                    record.get("model_id") or "",
                    str(record.get("task") or ""),
                    str(record.get("status") or "completed"),
                    float(record["elapsed_sec"]) if record.get("elapsed_sec") is not None else None,
                    int(record.get("num_structures") or 0),
                    record.get("output_dir") or "",
                    record.get("working_input") or "",
                    record.get("primary_mask_path") or "",
                    record.get("excel_path") or "",
                    record.get("html_report_path") or "",
                    record.get("mesh_dir") or "",
                    summary_json,
                ),
            )
            conn.commit()
        return case_id

    def list_cases(self, search_query: str = "", engine_filter: str = "") -> List[Dict[str, Any]]:
        sql = "SELECT * FROM cases WHERE 1=1"
        params: List[Any] = []
        if engine_filter and engine_filter != "all":
            sql += " AND engine = ?"
            params.append(engine_filter)
        if search_query.strip():
            q = f"%{search_query.strip()}%"
            sql += " AND (input_name LIKE ? OR patient_id LIKE ? OR task LIKE ? OR case_id LIKE ?)"
            params.extend([q, q, q, q])
        sql += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_case(self, case_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        return dict(row) if row else None

    def delete_case(self, case_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM cases WHERE case_id = ?", (case_id,))
            conn.commit()
        return cur.rowcount > 0

    def enqueue_batch_items(
        self,
        batch_id: str,
        input_paths: List[Path],
        engine: str,
        task: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        now = datetime.now().isoformat(timespec="seconds")
        pjson = json.dumps(params or {}, ensure_ascii=False)
        item_ids: List[str] = []
        with self._connect() as conn:
            for p in input_paths:
                iid = f"q_{uuid.uuid4().hex[:8]}"
                conn.execute(
                    """
                    INSERT INTO batch_queue (
                        item_id, batch_id, input_path, engine, task, params_json,
                        status, case_id, error_msg, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'pending', NULL, NULL, ?, ?)
                    """,
                    (iid, batch_id, str(p), engine, task, pjson, now, now),
                )
                item_ids.append(iid)
            conn.commit()
        return item_ids

    def update_batch_item(
        self,
        item_id: str,
        status: str,
        case_id: Optional[str] = None,
        error_msg: Optional[str] = None,
    ) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE batch_queue
                SET status = ?, case_id = COALESCE(?, case_id), error_msg = ?, updated_at = ?
                WHERE item_id = ?
                """,
                (status, case_id, error_msg, now, item_id),
            )
            conn.commit()

    def list_batch_items(self, batch_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if batch_id:
                rows = conn.execute(
                    "SELECT * FROM batch_queue WHERE batch_id = ? ORDER BY created_at ASC", (batch_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM batch_queue ORDER BY created_at DESC LIMIT 200").fetchall()
        return [dict(r) for r in rows]

    def export_cohort_excel(self, case_ids: Optional[List[str]], out_xlsx: Path) -> Path:
        """Merge selected (or all) archived cases into a single research cohort spreadsheet."""
        out_xlsx = Path(out_xlsx).resolve()
        out_xlsx.parent.mkdir(parents=True, exist_ok=True)
        cases = [self.get_case(cid) for cid in case_ids] if case_ids else self.list_cases()
        cases = [c for c in cases if c]

        summary_rows: List[Dict[str, Any]] = []
        organ_rows: List[Dict[str, Any]] = []
        for c in cases:
            bio: Dict[str, Any] = {}
            try:
                bio = json.loads(c.get("summary_json") or "{}")
            except Exception:
                bio = {}
            summary_rows.append(
                {
                    "case_id": c["case_id"],
                    "created_at": c["created_at"],
                    "patient_id": c.get("patient_id"),
                    "input_name": c.get("input_name"),
                    "modality": c.get("modality"),
                    "engine": c.get("engine"),
                    "task": c.get("task"),
                    "status": c.get("status"),
                    "num_structures": c.get("num_structures"),
                    "total_volume_ml": bio.get("total_segmented_volume_ml"),
                    "laa_950_pct": (bio.get("pulmonary") or {}).get("laa_950_pct"),
                    "liver_volume_ml": (bio.get("hepatic") or {}).get("liver_volume_ml"),
                    "liver_mean_hu": (bio.get("hepatic") or {}).get("liver_mean_hu"),
                }
            )
            # Load per-case JSON details if present
            out_dir = Path(c.get("output_dir") or "")
            jpath = out_dir / "segmentation_statistics.json"
            if out_dir.exists() and jpath.exists():
                try:
                    jdata = json.loads(jpath.read_text(encoding="utf-8"))
                    for s in jdata.get("structures", []):
                        organ_rows.append(
                            {
                                "case_id": c["case_id"],
                                "input_name": c.get("input_name"),
                                "label_id": s.get("label_id"),
                                "structure_key": s.get("structure_key"),
                                "structure_name_zh": s.get("structure_name_zh"),
                                "volume_ml": s.get("volume_ml"),
                                "mean_intensity": s.get("mean_intensity"),
                                "median_intensity": s.get("median_intensity"),
                            }
                        )
                except Exception:
                    pass

        with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
            pd.DataFrame(summary_rows).to_excel(writer, sheet_name="队列病例汇总", index=False)
            pd.DataFrame(organ_rows).to_excel(writer, sheet_name="队列器官明细", index=False)
        return out_xlsx
