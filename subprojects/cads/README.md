# Subproject: CADS v1.0 (167 Whole-Body CT Structures)

- **Upstream**: https://github.com/murong-xu/CADS
- **License**: CC BY 4.0
- **Isolated Weights Directory**: `SegTool/weights/cads/`
- **Bilingual Label Map**: `label_map.json` (Tasks 551–559 + unified `global_labels` with 167 structures and exact `task_to_global` index map)

When multiple CADS tasks are executed together, `CADSEngine.fuse_cads_masks()` maps every `(task_id, local_id)` to its unified `uint16` global ID while preserving each per-task mask in `sub_masks` for overlap-free quantitative analysis.
