"""
Optional local REST API wrapper over the shared 3D MedSeg Hub backend core.
Primary clinical desktop entrypoint is `python app/run_desktop.py` (PySide6).
"""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from analysis import compute_clinical_biomarkers, compute_mask_statistics, export_statistics_to_excel
from case_store import CaseStore
from engines import CADSEngine, GenericNNUNetEngine, MONAIEngine, TotalSegmentatorEngine
from image_io import load_or_convert_to_nifti
from runtime_manager import detect_host_hardware
from weight_manager import WeightManager
from worker_runner import execute_engine_job

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "app_config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as _f:
    APP_CONFIG: Dict[str, Any] = json.load(_f)

WEIGHTS_TS = (PROJECT_ROOT / APP_CONFIG["paths"]["totalsegmentator_weights"]).resolve()
WEIGHTS_CADS = (PROJECT_ROOT / APP_CONFIG["paths"]["cads_weights"]).resolve()
WEIGHTS_MONAI = (PROJECT_ROOT / APP_CONFIG["paths"].get("monai_weights", "./weights/monai")).resolve()
WEIGHTS_CUSTOM = (PROJECT_ROOT / APP_CONFIG["paths"]["custom_nnunet_weights"]).resolve()
OUTPUTS_ROOT = (PROJECT_ROOT / APP_CONFIG["paths"]["outputs_root"]).resolve()
CACHE_ROOT = (PROJECT_ROOT / APP_CONFIG["paths"]["cache_root"]).resolve()
RECORDS_ROOT = (PROJECT_ROOT / APP_CONFIG["paths"].get("records_root", "./records")).resolve()

for _d in (WEIGHTS_TS, WEIGHTS_CADS, WEIGHTS_MONAI, WEIGHTS_CUSTOM, OUTPUTS_ROOT, CACHE_ROOT, RECORDS_ROOT):
    _d.mkdir(parents=True, exist_ok=True)

def _opt_src(rel: Optional[str]) -> Optional[Path]:
    s = (rel or "").strip()
    return (PROJECT_ROOT / s).resolve() if s else None


TS_SRC = _opt_src(APP_CONFIG.get("external_codebases", {}).get("totalsegmentator_src"))
CADS_SRC = _opt_src(APP_CONFIG.get("external_codebases", {}).get("cads_src"))
MONAI_SRC = _opt_src(APP_CONFIG.get("external_codebases", {}).get("monai_src"))

ENGINES = {
    "totalsegmentator": TotalSegmentatorEngine(weights_dir=WEIGHTS_TS, source_dir=TS_SRC, project_root=PROJECT_ROOT),
    "cads": CADSEngine(weights_dir=WEIGHTS_CADS, source_dir=CADS_SRC, project_root=PROJECT_ROOT),
    "monai": MONAIEngine(weights_dir=WEIGHTS_MONAI, source_dir=MONAI_SRC, project_root=PROJECT_ROOT),
    "custom_nnunet": GenericNNUNetEngine(weights_dir=WEIGHTS_CUSTOM, project_root=PROJECT_ROOT),
}

WEIGHT_MANAGER = WeightManager(PROJECT_ROOT, APP_CONFIG, ENGINES)
CASE_STORE = CaseStore(RECORDS_ROOT / "cases.db")

JOBS: Dict[str, Dict[str, Any]] = {}
WS_CLIENTS: List[WebSocket] = []
EVENT_LOOP: Optional[asyncio.AbstractEventLoop] = None

app = FastAPI(title=APP_CONFIG["app_name"], version=APP_CONFIG["version"])
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1", "http://localhost"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def _on_startup() -> None:
    global EVENT_LOOP
    EVENT_LOOP = asyncio.get_running_loop()


def _broadcast_sync(payload: Dict[str, Any]) -> None:
    if EVENT_LOOP is None or not WS_CLIENTS:
        return

    async def _send_all() -> None:
        dead: List[WebSocket] = []
        for ws in list(WS_CLIENTS):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            if ws in WS_CLIENTS:
                WS_CLIENTS.remove(ws)

    asyncio.run_coroutine_threadsafe(_send_all(), EVENT_LOOP)


class RunJobRequest(BaseModel):
    input_path: str
    engine: str
    task: str
    params: Dict[str, Any] = {}
    compute_stats: bool = True


class DownloadModelRequest(BaseModel):
    mirror_prefix: str = ""


class SyncRegistryRequest(BaseModel):
    registry_url: Optional[str] = None


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "app_name": APP_CONFIG["app_name"],
        "version": APP_CONFIG["version"],
        "project_root": str(PROJECT_ROOT),
        "weights_root": str((PROJECT_ROOT / APP_CONFIG["paths"]["weights_root"]).resolve()),
        "disclaimer": APP_CONFIG["clinical_disclaimer"],
    }


@app.get("/api/hardware")
def hardware_info() -> Dict[str, Any]:
    from docker_runner import detect_docker_environment

    hw = detect_host_hardware()
    hw["execution_mode"] = APP_CONFIG.get("execution_mode", "docker")
    hw["docker"] = detect_docker_environment(APP_CONFIG)
    return hw


@app.get("/api/subprojects")
def get_subprojects() -> Dict[str, Any]:
    return {"subprojects": WEIGHT_MANAGER.load_subprojects()}


@app.get("/api/presets")
def get_presets() -> Dict[str, Any]:
    reg = WEIGHT_MANAGER.load_registry()
    return {"presets": reg.get("clinical_presets", []), "mirrors": reg.get("mirrors", [])}


@app.get("/api/models")
def get_models(subproject: Optional[str] = None) -> Dict[str, Any]:
    return {"models": WEIGHT_MANAGER.list_models_with_status(subproject_filter=subproject)}


@app.post("/api/models/sync")
def sync_models(req: SyncRegistryRequest) -> Dict[str, Any]:
    try:
        data = WEIGHT_MANAGER.sync_from_github(req.registry_url)
        return {"status": "synced", "updated_at": data.get("updated_at"), "count": len(data.get("models", []))}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/models/{model_id}/download")
def start_model_download(model_id: str, req: DownloadModelRequest) -> Dict[str, Any]:
    job_id = f"dl_{uuid.uuid4().hex[:8]}"
    JOBS[job_id] = {
        "job_id": job_id,
        "type": "download",
        "model_id": model_id,
        "status": "running",
        "progress": 0,
        "message": "准备下载权重...",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    def _worker() -> None:
        def _cb(pct: int, msg: str) -> None:
            JOBS[job_id]["progress"] = pct
            JOBS[job_id]["message"] = msg
            _broadcast_sync({"event": "job_update", "job": JOBS[job_id]})

        try:
            out_dir = WEIGHT_MANAGER.download_model(model_id, mirror_prefix=req.mirror_prefix, progress_cb=_cb)
            JOBS[job_id]["status"] = "completed"
            JOBS[job_id]["progress"] = 100
            JOBS[job_id]["output_dir"] = str(out_dir)
            JOBS[job_id]["message"] = "权重下载并安装完成，可离线使用"
        except Exception as exc:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["message"] = f"下载失败: {exc}"
        finally:
            _broadcast_sync({"event": "job_update", "job": JOBS[job_id]})

    threading.Thread(target=_worker, daemon=True).start()
    return JOBS[job_id]


@app.post("/api/models/import-offline")
async def import_offline_weights(
    engine: Optional[str] = Form(default=None),
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    tmp_path = CACHE_ROOT / f"offline_{uuid.uuid4().hex[:8]}_{Path(file.filename or 'pkg.zip').name}"
    try:
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        res = WEIGHT_MANAGER.import_offline_package(tmp_path, engine)
        return {"status": "imported", **res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


@app.post("/api/jobs/run")
def run_segmentation_job(req: RunJobRequest) -> Dict[str, Any]:
    engine = ENGINES.get(req.engine)
    if not engine:
        raise HTTPException(status_code=400, detail=f"未知引擎: {req.engine}")

    input_path = Path(req.input_path).resolve()
    if not input_path.exists():
        raise HTTPException(status_code=404, detail=f"输入影像路径不存在: {input_path}")

    job_id = f"seg_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}"
    job_out_dir = OUTPUTS_ROOT / job_id
    job_out_dir.mkdir(parents=True, exist_ok=True)

    JOBS[job_id] = {
        "job_id": job_id,
        "type": "segmentation",
        "engine": req.engine,
        "task": req.task,
        "input_path": str(input_path),
        "output_dir": str(job_out_dir),
        "status": "running",
        "progress": 2,
        "message": "任务已创建，正在检查输入格式...",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    def _worker() -> None:
        def _cb(pct: int, msg: str) -> None:
            JOBS[job_id]["progress"] = pct
            JOBS[job_id]["message"] = msg
            _broadcast_sync({"event": "job_update", "job": JOBS[job_id]})

        try:
            working_input, io_meta = load_or_convert_to_nifti(input_path, job_out_dir / "input_converted.nii.gz")
            result, exec_label = execute_engine_job(
                project_root=PROJECT_ROOT,
                app_config=APP_CONFIG,
                engine_id=req.engine,
                payload={
                    "action": "infer",
                    "engine": req.engine,
                    "weights_dir": str(engine.weights_dir),
                    "source_dir": str(engine.source_dir) if engine.source_dir else None,
                    "input_path": str(working_input),
                    "output_dir": str(job_out_dir),
                    "task": req.task,
                    "params": req.params,
                },
                progress_cb=_cb,
            )

            stats_rows: List[Dict[str, Any]] = []
            biomarkers: Dict[str, Any] = {}
            excel_path: Optional[Path] = None
            pmask = result.get("primary_mask_path")
            if req.compute_stats and pmask and Path(pmask).exists():
                _cb(94, "正在计算 3D 形态学与临床衍生指标...")
                stats_rows = compute_mask_statistics(
                    working_input,
                    Path(pmask),
                    label_names=result.get("label_map"),
                    modality=io_meta.get("modality", "CT"),
                )
                biomarkers = compute_clinical_biomarkers(
                    stats_rows,
                    working_input,
                    Path(pmask),
                    modality=io_meta.get("modality", "CT"),
                    hu_verified=bool(io_meta.get("hu_verified", False)),
                )
                excel_path = export_statistics_to_excel(
                    stats_rows,
                    job_out_dir / f"{job_id}_statistics.xlsx",
                    meta={"应用名称": APP_CONFIG["app_name"], "分割引擎": req.engine, "任务": req.task},
                    biomarkers=biomarkers,
                )

            CASE_STORE.add_case(
                {
                    "case_id": job_id,
                    "modality": io_meta.get("modality", "CT"),
                    "input_path": str(input_path),
                    "input_name": input_path.name,
                    "engine": req.engine,
                    "task": req.task,
                    "status": "completed",
                    "num_structures": len(stats_rows),
                    "output_dir": str(job_out_dir),
                    "working_input": str(working_input),
                    "primary_mask_path": pmask or "",
                    "excel_path": str(excel_path) if excel_path else "",
                    "summary": biomarkers,
                }
            )

            JOBS[job_id].update(
                {
                    "status": "completed",
                    "progress": 100,
                    "message": "分割与定量分析已完成",
                    "primary_mask_path": pmask,
                    "mask_files": result.get("mask_files", []),
                    "stats": stats_rows,
                    "biomarkers": biomarkers,
                    "excel_path": str(excel_path) if excel_path else None,
                }
            )
        except Exception as exc:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["message"] = f"推理失败: {exc}"
        finally:
            _broadcast_sync({"event": "job_update", "job": JOBS[job_id]})

    threading.Thread(target=_worker, daemon=True).start()
    return JOBS[job_id]


@app.get("/api/cases")
def list_cases(q: str = "", engine: str = "all") -> Dict[str, Any]:
    return {"cases": CASE_STORE.list_cases(search_query=q, engine_filter=engine)}


@app.get("/api/jobs")
def list_jobs() -> Dict[str, Any]:
    return {"jobs": sorted(JOBS.values(), key=lambda x: x.get("created_at", ""), reverse=True)}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="任务不存在")
    return JOBS[job_id]


@app.websocket("/ws/progress")
async def websocket_progress(websocket: WebSocket) -> None:
    await websocket.accept()
    WS_CLIENTS.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        if websocket in WS_CLIENTS:
            WS_CLIENTS.remove(websocket)
