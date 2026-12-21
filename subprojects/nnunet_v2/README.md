# Subproject: Generic nnU-Net v2 Plugin

- **Upstream**: https://github.com/MIC-DKFZ/nnUNet
- **License**: Apache-2.0
- **Isolated Weights Directory**: `SegTool/weights/custom_nnunet/`
- **Bilingual Label Map**: Auto-loaded from each installed dataset's `dataset.json` (fallback template in `label_map.json`).

Inputs are staged cleanly into an isolated temporary folder as `case_0000.nii.gz` before invoking `nnunetv2.inference.predict_from_raw_data`, preventing accidental inference on sibling files.
