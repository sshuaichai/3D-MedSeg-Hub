from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_dockerfiles_and_compose_present():
    for name in ("Dockerfile.base", "Dockerfile.totalseg", "Dockerfile.cads", "Dockerfile.monai", "Dockerfile.nnunet", ".dockerignore"):
        fp = PROJECT_ROOT / "docker" / name
        assert fp.is_file(), f"Missing {fp}"
    base_txt = (PROJECT_ROOT / "docker" / "Dockerfile.base").read_text(encoding="utf-8")
    assert 'ENTRYPOINT ["python", "/app/backend/worker_runner.py"]' in base_txt

    compose_txt = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for svc in ("base:", "totalseg:", "cads:", "monai:", "nnunet:"):
        assert svc in compose_txt


def test_config_defaults_to_docker_mode():
    cfg = json.loads((PROJECT_ROOT / "config" / "app_config.json").read_text(encoding="utf-8"))
    assert cfg["execution_mode"] == "docker"
    assert cfg["version"] == "3.1.0"
    for eid in ("totalsegmentator", "cads", "monai", "custom_nnunet"):
        assert eid in cfg["docker"]["images"]
        assert cfg["external_codebases"].get(eid.replace("custom_nnunet", "totalsegmentator") + "_src", "") == ""


def test_validate_bind_path_and_chinese_translation(tmp_path: Path):
    from docker_runner import (
        build_docker_run_command,
        translate_payload_to_container,
        translate_result_to_host,
        validate_bind_path,
    )

    # Reject filesystem roots
    root_path = Path("C:/") if os.name == "nt" else Path("/")
    with pytest.raises(ValueError, match="禁止"):
        validate_bind_path(root_path, must_exist=True, allow_file=False)

    # Reject dangerous overlapping output_dir >= readonly weights/input
    parent_d = tmp_path / "ov_parent"
    sub_w = parent_d / "weights"
    sub_w.mkdir(parents=True)
    with pytest.raises(ValueError, match="安全限制"):
        build_docker_run_command(
            docker_exe="docker",
            image="medseg-hub-totalseg:v2.1.0",
            weights_dir=sub_w,
            cidfile=tmp_path / "ov.cid",
            output_dir=parent_d,
            weights_readonly=True,
        )

    # Accept Chinese & space directory names
    cn_in = tmp_path / "病例 数据"
    cn_out = tmp_path / "输出 目录"
    cn_w = tmp_path / "权重"
    for d in (cn_in, cn_out, cn_w):
        d.mkdir(parents=True)
    scan = cn_in / "患者_CT.nii.gz"
    scan.write_bytes(b"fake")

    payload = {
        "protocol_version": 1,
        "action": "infer",
        "engine": "totalsegmentator",
        "weights_dir": str(cn_w),
        "source_dir": r"D:\should_be_dropped",
        "input_path": str(scan),
        "output_dir": str(cn_out),
        "task": "total",
    }
    cp, c2h = translate_payload_to_container(payload, scan, cn_out, cn_w)
    assert "source_dir" not in cp
    assert cp["input_path"] == "/workspace/input/患者_CT.nii.gz"
    assert cp["output_dir"] == "/workspace/output"
    assert cp["weights_dir"] == "/workspace/weights"

    host_res = translate_result_to_host(
        {
            "primary_mask_path": "/workspace/output/segmentation_multilabel.nii.gz",
            "mask_files": ["/workspace/output/a.nii.gz"],
            "sub_masks": {"551": "/workspace/output/cads_task_551/m.nii.gz"},
            "output_dir": "/workspace/output",
        },
        c2h,
    )
    assert Path(host_res["primary_mask_path"]) == (cn_out / "segmentation_multilabel.nii.gz").resolve()
    assert Path(host_res["sub_masks"]["551"]) == (cn_out / "cads_task_551" / "m.nii.gz").resolve()

    cmd = build_docker_run_command(
        docker_exe="docker",
        image="medseg-hub-totalseg:v2.1.0",
        weights_dir=cn_w,
        cidfile=tmp_path / "c.cid",
        input_dir=cn_in,
        output_dir=cn_out,
        weights_readonly=True,
        use_gpu=True,
        engine_id="totalsegmentator",
    )
    joined = " ".join(cmd)
    assert "readonly" in joined
    assert "--gpus all" in joined
    assert "--cidfile" in cmd
    assert "/tmp:rw,size=2g" in joined


def test_docker_runner_ndjson_pull_and_cpu_fallback_with_mock_cli(tmp_path: Path):
    """Verify DockerEngineRunner end-to-end against a fake docker CLI script (zero Conda fallback)."""
    from docker_runner import DockerEngineRunner, detect_docker_environment

    shim_py = tmp_path / "fake_docker.py"
    log_file = tmp_path / "docker_calls.jsonl"
    shim_py.write_text(
        f"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
with open({str(log_file)!r}, "a", encoding="utf-8") as lf:
    lf.write(json.dumps(args) + "\\n")
if not args:
    sys.exit(1)
if args[0] == "info":
    print(json.dumps({{"ServerVersion": "27.4.0", "OSType": "linux", "Runtimes": {{"nvidia": {{}}}}}}))
    sys.exit(0)
if args[0] == "image" and args[1] == "inspect":
    state = Path({str(tmp_path / 'pulled.flag')!r})
    sys.exit(0 if state.exists() else 1)
if args[0] == "pull":
    Path({str(tmp_path / 'pulled.flag')!r}).write_text("ok")
    print("Downloaded newer image")
    sys.exit(0)
if args[0] == "rm":
    sys.exit(0)
if args[0] == "run":
    raw = sys.stdin.read()
    # Simulate GPU runtime failure on first attempt to verify container CPU fallback!
    if "--gpus" in args:
        sys.stderr.write("Error response from daemon: could not select device driver nvidia\\n")
        sys.exit(125)
    p = json.loads(raw)
    print(json.dumps({{"type": "progress", "pct": 50, "msg": "in container"}}))
    print(json.dumps({{"type": "result", "data": {{
        "engine": p["engine"],
        "task": p["task"],
        "input_path": p["input_path"],
        "output_dir": p["output_dir"],
        "primary_mask_path": "/workspace/output/segmentation_multilabel.nii.gz",
        "mask_files": ["/workspace/output/segmentation_multilabel.nii.gz"],
        "sub_masks": {{}},
        "label_map": {{}},
        "warnings": [],
        "metadata": {{"container_device": p.get("params", {{}}).get("device")}}
    }}}}))
    sys.exit(0)
""",
        encoding="utf-8",
    )
    if os.name == "nt":
        shim_cmd = tmp_path / "docker.cmd"
        shim_cmd.write_text(f'@echo off\n"{sys.executable}" "{shim_py}" %*\n', encoding="utf-8")
        docker_bin = str(shim_cmd)
    else:
        shim_cmd = tmp_path / "docker"
        shim_cmd.write_text(f'#!/bin/sh\n"{sys.executable}" "{shim_py}" "$@"\n', encoding="utf-8")
        shim_cmd.chmod(shim_cmd.stat().st_mode | stat.S_IEXEC)
        docker_bin = str(shim_cmd)

    cfg = {
        "execution_mode": "docker",
        "docker": {
            "auto_pull": True,
            "use_gpu": True,
            "cpu_fallback_in_container": True,
            "shm_size": "2gb",
            "images": {"totalsegmentator": "medseg-hub-totalseg:v2.1.0"},
        },
    }

    info = detect_docker_environment(cfg, docker_bin=docker_bin)
    assert info["cli_installed"] is True
    assert info["daemon_running"] is True
    assert info["gpu_available"] is True

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    w_dir = tmp_path / "w"
    for d in (in_dir, out_dir, w_dir):
        d.mkdir()
    inp = in_dir / "scan.nii.gz"
    inp.write_bytes(b"fake")

    runner = DockerEngineRunner(PROJECT_ROOT, cfg, docker_bin=docker_bin)
    progress_msgs = []
    res = runner.run_job(
        payload={
            "action": "infer",
            "engine": "totalsegmentator",
            "weights_dir": str(w_dir),
            "input_path": str(inp),
            "output_dir": str(out_dir),
            "task": "total",
            "params": {"device": "gpu"},
        },
        progress_cb=lambda p, m: progress_msgs.append((p, m)),
    )
    assert Path(res["primary_mask_path"]) == (out_dir / "segmentation_multilabel.nii.gz").resolve()
    assert res["metadata"]["container_device"] == "cpu"
    assert any("CPU" in m for _, m in progress_msgs)
    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert any(c[0] == "pull" for c in calls)


def test_shortcut_sync_all_modes(tmp_path: Path):
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from sync_shortcut import read_shortcut_info, remove_desktop_shortcut, sync_desktop_shortcut

    fake_desk = tmp_path / "Desktop"
    fake_desk.mkdir()

    for mode in ("standalone_exe", "docker_fullstack", "source_dev"):
        res = sync_desktop_shortcut(
            PROJECT_ROOT,
            mode=mode,
            shortcut_name="3D MedSeg Hub Test",
            desktop_dir=fake_desk,
            update_config=False,
        )
        assert Path(res["shortcut_path"]).exists()
        if os.name == "nt":
            info = read_shortcut_info("3D MedSeg Hub Test", desktop_dir=fake_desk)
            assert info["exists"] is True
            assert info["arguments"] == res["arguments"]

    rm = remove_desktop_shortcut("3D MedSeg Hub Test", desktop_dir=fake_desk)
    assert rm["removed"] is True


def test_shortcut_dialog_headless():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    for p in (str(PROJECT_ROOT / "app"), str(PROJECT_ROOT / "backend"), str(PROJECT_ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from PySide6.QtWidgets import QApplication
    from shortcut_dialog import ShortcutSyncDialog

    app = QApplication.instance() or QApplication([])
    cfg = json.loads((PROJECT_ROOT / "config" / "app_config.json").read_text(encoding="utf-8"))
    dlg = ShortcutSyncDialog(PROJECT_ROOT, cfg)
    assert len(dlg.radios) == 3
    dlg.close()
    app.processEvents()
