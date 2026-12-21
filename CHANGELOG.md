# Changelog

All notable changes to **3D MedSeg Hub** are documented here.

## [3.0.0] - 2026-12-21
### Added
- **Windows One-Click GUI App Installer (`3D-MedSeg-Hub-Setup-v3.0.0-Win64.exe`)**: Built with Inno Setup 6, supporting user-selectable install directories, non-admin per-user install by default, desktop/start-menu shortcuts, graceful upgrade over running app, and automatic `%LOCALAPPDATA%\3D-MedSeg-Hub` data redirection when installed under `Program Files`.
- **GitHub Releases Public Weights Hosting (`weights-v1.0`)**: SHA-256 verified, atomic staging auto-download for adapted public nnU-Net v2 weights (KiTS23, Synapse, BraTS 2020, BUSI Breast US, CAMUS EchoGAINS) with explicit upstream licenses in `WEIGHTS_LICENSES.md`.
- **3D Rendering Gallery (3D 渲染长廊)**: 4/6/8-up comparative multi-case 3D PBR & MPR viewer with single shared WebGL2 context, synchronized orbit/pan/auto-spin, anatomical cine-sweep (1×/1.5×/2×), and per-cell Dual/Quad layouts.
- **True Physical Aspect Ratio MPR + Dual/Quad Layouts**: Automatic voxel spacing correction (`dx/dy/dz`) for Coronal/Sagittal CT/MRI slices, plus `四屏 / 轴+3D / 冠+3D / 矢+3D` viewports in both Workspace and 3D Gallery.
- **Publication-Grade Palettes, ROI Box Magnifier & Right-Drawer Case Browser**: 5 colorblind-safe journal palettes (Radiology / Nature NPG / Okabe-Ito / Paul Tol / High-Contrast), custom 3D background switcher, top-right ROI box magnifier, resizable left sidebar, and 1,000+ case right-drawer segmented/browse list with pagination & instant search.
- **75+ Public Models (≤8GB VRAM) & Multi-Model Fusion**: TotalSegmentator v3/v2, CADS 167, MIC-DKFZ nnU-Net v2 (LIDC-IDRI / MSD-Lung / NSCLC-Radiomics), MONAI Model Zoo, and public Ultrasound ONNX/nnU-Net models with union/vote/distinct label fusion.

## [2.0.0] - 2026-12-20
### Added
- **Subproject Plugin Ecosystem (`subprojects/`)**: Standardized `manifest.json`, `release.json`, bilingual `label_map.json`, and `README.md` for `totalsegmentator`, `cads`, `monai`, and `nnunet_v2`.
- **Registry Schema v2.0 (`registry/models.json`, `registry/subprojects.json`, `registry/schema.json`)**: Multi-folder verification (`expected_folders`), SHA-256 checksums, release asset metadata, and clinical tags.
- **Multi-Engine Runtime Isolation (`backend/runtime_manager.py`, `backend/worker_runner.py`)**: Automatic host GPU detection via `nvidia-smi`, conda/venv Python environment discovery, versioned NDJSON subprocess worker protocol, and clean process-tree cancellation.
- **MONAI Subproject Engine (`backend/engines/monai_engine.py`)**: Support for `wholeBody_ct_segmentation`, `spleen_ct_segmentation`, `pancreas_ct_dints_segmentation`, and `vista3d`.
- **CADS Multi-Task Fusion**: Exact `(task_id, local_id) -> global_id` `uint16` fusion with spatial geometry validation and non-destructive per-task sub-mask retention.
- **Smart Medical Image I/O (`backend/image_io.py`)**: Multi-series DICOM directory scanning, NRRD/MHA/MHD/NIfTI conversion, and CT/MR modality + window/level auto-detection.
- **3D Morphometry & Clinical Derived Biomarkers (`backend/analysis.py`)**: Surface area (cm²), equivalent diameter, sphericity, bounding box, max diameter, connected components, HU percentiles, bilateral organ symmetry, pulmonary LAA-950%, liver-spleen HU difference/ratio, vertebral trabecular HU, and body composition summaries.
- **Exports & Clinical Reports (`backend/mesh_export.py`, `backend/report_generator.py`)**: Binary STL and ASCII OBJ meshes in physical mm coordinates, per-structure binary NIfTI masks, 4-sheet formatted Excel, CSV/JSON, and self-contained bilingual HTML clinical report with embedded tri-planar & 3D snapshots.
- **Persistent Case Archive & Batch Queue (`backend/case_store.py`, `backend/batch_runner.py`)**: SQLite history database (`records/cases.db`), unattended batch folder processing, and cohort Excel summary export.
- **Upgraded Native PySide6 Workstation (`app/`)**: Drag-and-drop input, multi-series DICOM picker, physical-aspect-ratio MPR with synchronized crosshairs, right-drag W/L, hover HU & organ name readout, `uint16`-safe LUT, interactive 4th-quadrant 3D surface/MIP viewer (with optional PyVista/VTK acceleration), Settings/Runtime dialog, upgraded Model Hub dialog with subproject tabs and `.segpkg` offline packaging.
- **GitHub Ecosystem Tooling & CI/CD**: `scripts/release_tools.py`, updated `scripts/build_exe.py`, `.github/workflows/ci.yml`, `.github/workflows/release.yml`, and automated `pytest` suite.

### Changed
- Removed legacy unused Electron prototype (`desktop/`). PySide6 (`app/`) is now the sole desktop frontend; `backend/main.py` remains an optional local REST API wrapper.
- Fixed `TotalSegmentatorEngine.check_model_installed` to verify all sub-model folders (e.g., 291–295).
- Fixed `GenericNNUNetEngine` input staging to isolate the single input file as `case_0000.nii.gz`.
- Hardened `WeightManager` archive extraction with `os.path.commonpath` Zip-Slip checks, SHA-256 verification, and `.segpkg` manifest roundtripping.
