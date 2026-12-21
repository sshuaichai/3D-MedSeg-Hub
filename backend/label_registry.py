"""Authoritative dynamic label registry & honest anatomy preview resolver."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Official 25-vertebra MRI labels (TotalSegmentator vertebrae_mr Task 756)
_VERTEBRAE_MR_LABELS: List[Tuple[int, str, str]] = [
    (1, "sacrum", "骶骨"),
    (2, "vertebrae_L5", "腰椎 L5"),
    (3, "vertebrae_L4", "腰椎 L4"),
    (4, "vertebrae_L3", "腰椎 L3"),
    (5, "vertebrae_L2", "腰椎 L2"),
    (6, "vertebrae_L1", "腰椎 L1"),
    (7, "vertebrae_T12", "胸椎 T12"),
    (8, "vertebrae_T11", "胸椎 T11"),
    (9, "vertebrae_T10", "胸椎 T10"),
    (10, "vertebrae_T9", "胸椎 T9"),
    (11, "vertebrae_T8", "胸椎 T8"),
    (12, "vertebrae_T7", "胸椎 T7"),
    (13, "vertebrae_T6", "胸椎 T6"),
    (14, "vertebrae_T5", "胸椎 T5"),
    (15, "vertebrae_T4", "胸椎 T4"),
    (16, "vertebrae_T3", "胸椎 T3"),
    (17, "vertebrae_T2", "胸椎 T2"),
    (18, "vertebrae_T1", "胸椎 T1"),
    (19, "vertebrae_C7", "颈椎 C7"),
    (20, "vertebrae_C6", "颈椎 C6"),
    (21, "vertebrae_C5", "颈椎 C5"),
    (22, "vertebrae_C4", "颈椎 C4"),
    (23, "vertebrae_C3", "颈椎 C3"),
    (24, "vertebrae_C2", "颈椎 C2"),
    (25, "vertebrae_C1", "颈椎 C1"),
]

_LIVER_SEG_8: List[Tuple[int, str, str]] = [
    (1, "liver_segment_1", "肝 S1 段 (尾状叶)"),
    (2, "liver_segment_2", "肝 S2 段 (左外上)"),
    (3, "liver_segment_3", "肝 S3 段 (左外下)"),
    (4, "liver_segment_4", "肝 S4 段 (左内叶)"),
    (5, "liver_segment_5", "肝 S5 段 (右前下)"),
    (6, "liver_segment_6", "肝 S6 段 (右后下)"),
    (7, "liver_segment_7", "肝 S7 段 (右后上)"),
    (8, "liver_segment_8", "肝 S8 段 (右前上)"),
]

_SUPPLEMENTAL_LABELS: Dict[str, List[Tuple[int, str, str]]] = {
    "ts_vertebrae_mr": _VERTEBRAE_MR_LABELS,
    "ts_vertebrae_body": [(i, f"vertebrae_body_{i}", f"椎体 {i}") for i in range(1, 25)],
    "ts_vertebrae_pp": _VERTEBRAE_MR_LABELS,
    "ts_liver_segments": _LIVER_SEG_8,
    "ts_liver_segments_mr": _LIVER_SEG_8,
    "ts_liver_lesions": [(1, "liver_tumor", "肝肿瘤/病灶")],
    "ts_liver_lesions_mr": [(1, "liver_tumor", "MRI 肝病灶")],
    "ts_brain_aneurysm": [(1, "brain_aneurysm", "脑动脉瘤")],
    "ts_cerebral_bleed": [(1, "intracerebral_hemorrhage", "脑出血灶")],
    "ts_body_mr": [(1, "body_trunc", "躯干"), (2, "body_extremities", "四肢")],
    "ts_breasts": [(1, "breast", "乳腺")],
    "ts_hip_implant": [(1, "hip_implant", "髋关节假体")],
    "ts_trunk_cavities": [(1, "abdominal_cavity", "腹腔"), (2, "thoracic_cavity", "胸腔"), (3, "pericardium", "心包腔")],
    "monai_brats_mri": [(1, "necrotic_tumor_core", "坏死核心 NCR"), (2, "peritumoral_edema", "瘤周水肿 ED"), (3, "enhancing_tumor", "增强肿瘤 ET")],
    "nnunet_brats2020_368": [(1, "necrotic_tumor_core", "坏死核心 NCR"), (2, "peritumoral_edema", "瘤周水肿 ED"), (3, "enhancing_tumor", "增强肿瘤 ET")],
    "nnunet_synapse_180": [
        (1, "aorta", "主动脉"), (2, "gallbladder", "胆囊"), (3, "left_kidney", "左肾"),
        (4, "right_kidney", "右肾"), (5, "liver", "肝脏"), (6, "pancreas", "胰腺"),
        (7, "spleen", "脾脏"), (8, "stomach", "胃"),
    ],
    "monai_renal_cect": [(1, "kidney_cortex", "肾皮质"), (2, "kidney_medulla", "肾髓质"), (3, "kidney_pelvis", "肾盂"), (4, "renal_cyst", "肾囊肿")],
    "monai_renal_unest": [(1, "kidney_cortex", "肾皮质"), (2, "kidney_medulla", "肾髓质"), (3, "kidney_pelvis", "肾盂"), (4, "renal_cyst", "肾囊肿")],
    "kits23_kidney_tumor": [(1, "kidney", "肾实质"), (2, "kidney_tumor", "肾肿瘤"), (3, "kidney_cyst", "肾囊肿")],
    "nnunet_lidc_nodules": [(1, "lung_nodule", "肺结节 (LIDC-IDRI)")],
    "nnunet_msd_lung": [(1, "lung_cancer", "肺肿瘤/大结节 (MSD-Lung)")],
    "nnunet_nsclc_radiomics": [(1, "nsclc_tumor", "非小细胞肺癌病灶 (NSCLC)")],
    "lits_liver_tumor": [(1, "liver", "肝脏"), (2, "liver_tumor", "肝肿瘤")],
    "lnq2023_mediastinal_lymph_nodes": [(1, "mediastinal_lymph_node", "纵隔/肺门淋巴结")],
    "us_camus_cardiac": [(1, "lv_cavity", "左心室腔"), (2, "lv_myocardium", "左室心肌")],
    "us_camus_nnunet_echogains": [(1, "lv_cavity", "左心室腔"), (2, "lv_myocardium", "左室心肌")],
    "us_echonet_dynamic": [(1, "lv_cavity", "左心室腔")],
    "us_medsam2_heart": [(1, "lv_cavity", "左心室腔"), (2, "lv_myocardium", "左室心肌"), (3, "left_atrium", "左心房")],
    "us_busi_breast": [(1, "breast_lesion", "乳腺病灶")],
    "us_breast_nnunet_candidate": [(1, "breast_lesion_benign", "良性乳腺病灶"), (2, "breast_lesion_malignant", "恶性乳腺病灶")],
    "us_laborview_obstetric": [(1, "pubic_symphysis", "耻骨联合"), (2, "fetal_head", "胎头")],
    "us_ultrasam_fetal_abdomen": [(1, "fetal_abdomen", "胎儿腹部轮廓")],
    "us_pocus_aorta": [(1, "abdominal_aorta", "腹主动脉")],
    "us_tn3k_thyroid": [(1, "thyroid_gland", "甲状腺腺体"), (2, "thyroid_nodule", "甲状腺结节")],
    "us_hc18_fetal_head": [(1, "fetal_head", "胎儿头颅轮廓")],
    "us_ultrasam_us43d": [(1, "ultrasam_target", "通用超声多器官/病灶目标")],
    "us_samus_us30k": [(1, "samus_target", "通用多部位超声目标")],
    "monai_prostate_mri": [(1, "central_gland", "前列腺中央腺体/移行带"), (2, "peripheral_zone", "前列腺外周带")],
    "monai_pediatric_abdomen_ct": [(1, "liver", "肝脏"), (2, "spleen", "脾脏"), (3, "pancreas", "胰腺")],
    "monai_btcv_swin_unetr": [
        (1, "spleen", "脾脏"), (2, "kidney_right", "右肾"), (3, "kidney_left", "左肾"),
        (4, "gallbladder", "胆囊"), (5, "esophagus", "食管"), (6, "liver", "肝脏"),
        (7, "stomach", "胃"), (8, "aorta", "主动脉"), (9, "inferior_vena_cava", "下腔静脉"),
        (10, "portal_vein_and_splenic_vein", "门静脉与脾静脉"), (11, "pancreas", "胰腺"),
        (12, "adrenal_gland_right", "右侧肾上腺"), (13, "adrenal_gland_left", "左侧肾上腺"),
    ],
    "mri_brainssl_tumor": [(1, "peritumoral_edema", "瘤周水肿 ED"), (2, "necrotic_tumor_core", "非增强核心 NCR"), (3, "enhancing_tumor", "增强肿瘤 ET")],
}


def classify_label_group(key: str, zh: str = "") -> Tuple[str, str]:
    """Map any individual label key to a clean anatomical category (id, zh_label)."""
    s = (key or "").lower()
    if re.match(r"^rib_", s) or "costal" in s or "sternum" in s or "clavicula" in s or "scapula" in s:
        return ("ribs_chest_bone", "肋骨与胸廓骨")
    if "vertebra" in s or s == "sacrum" or "spinal" in s:
        return ("spine", "脊柱与椎体")
    if "hip" in s or "femur" in s or "humerus" in s or "skull" in s:
        return ("bones_pelvis", "骨盆与长骨/颅骨")
    if "lung" in s or "trachea" in s or "bronch" in s or "airway" in s or "pleural" in s:
        return ("lung_airway", "肺与气道")
    if "heart" in s or "atrial" in s or "pericard" in s or "lv_" in s or "coronary" in s:
        return ("heart", "心脏与心包")
    if any(k in s for k in ("aorta", "artery", "arteries", "vein", "vena", "portal", "carotid", "subclavian", "iliac_", "vessel")):
        return ("vessels", "血管系统")
    if "liver" in s or "gallbladder" in s or "biliary" in s:
        return ("liver_biliary", "肝胆与肝段")
    if "kidney" in s or "adrenal" in s or "urinary" in s or "bladder" in s or "prostate" in s or "renal" in s:
        return ("renal_uro", "泌尿与肾脏")
    if any(k in s for k in ("spleen", "pancreas", "stomach", "esophagus", "duodenum", "small_bowel", "colon", "bowel")):
        return ("gi_spleen", "消化道与脾胰")
    if any(k in s for k in ("brain", "tumor", "edema", "necrotic", "enhancing", "hemorrhage", "aneurysm", "ventricle")):
        return ("brain_lesion", "脑与病灶")
    if any(k in s for k in ("muscle", "gluteus", "autochthon", "iliopsoas", "psoas")):
        return ("muscles", "肌群")
    return ("other", "其他结构")


def resolve_honest_preview(m: Dict[str, Any]) -> Dict[str, str]:
    """
    Strictly matched (modality, region, model_id) preview resolver.
    Never shows BUSI breast US for thyroid/cardiac/fetal/MRI T1!
    """
    mid = (m.get("id") or "").lower()
    mod = (m.get("modality") or "CT").upper()
    if mod == "US":
        if "busi" in mid or "breast" in mid:
            return {"url": "/assets/public_samples/public_us_busi_malignant_fusion.png", "caption": "真实公开超声：BUSI 乳腺超声影像（良/恶性病灶专家边界叠加）。", "kind": "real_2d_fusion"}
        if "camus" in mid:
            return {"url": "/assets/public_samples/public_us_camus_cardiac_fusion.png", "caption": "真实公开心脏超声：CAMUS 四腔心 15 帧心动周期 + Augmented-CAMUS ONNX 实测（LV Dice 0.99 / 心肌 0.96）。", "kind": "real_2d_fusion"}
        if "echonet" in mid:
            return {"url": "/assets/public_samples/public_us_echonet_lv_fusion.png", "caption": "真实公开心脏超声：CAMUS 四腔心 + EchoNet-Dynamic ONNX 实测左室腔分割（Dice 0.85）。", "kind": "real_2d_fusion"}
        if "tn3k" in mid or "thyroid" in mid:
            return {"url": "", "caption": "甲状腺超声 (TN3K) 槽位：暂无本地公开甲状腺超声样例与官方直连权重。", "kind": "unavailable"}
        if "hc18" in mid or "fetal" in mid:
            return {"url": "", "caption": "产科胎儿头围超声 (HC18) 槽位：暂无本地公开胎头超声样例与官方直连权重。", "kind": "unavailable"}
        return {"url": "/assets/public_samples/public_us_busi_fusion.png", "caption": "通用超声基础模型参考样例（BUSI 乳腺超声）；支持导入任意超声图像/视频自动分割。", "kind": "real_2d_fusion"}

    if mod.startswith("MR") or mid.endswith("_mr"):
        if "whole_brain" in mid:
            return {"url": "/assets/public_samples/public_mri_brats_3d.png", "caption": "MONAI 全脑 MRI 133 结构分区模型已本地就绪；导入 T1 脑部 MRI 自动分割 132 个脑区（海马/杏仁核/丘脑/皮层脑回/小脑/脑室）。", "kind": "real_3d"}
        if "brats" in mid:
            return {"url": "/assets/public_samples/public_mri_brats_4seq_fusion.png", "caption": "真实 4 序列 MRI：BraTSGLI10（FLAIR / T1 / T1Gd 增强 / T2）+ 三区肿瘤标签。", "kind": "real_2d_fusion"}
        if "aneurysm" in mid:
            return {"url": "/assets/public_samples/public_mri_brats_3d.png", "caption": "真实脑部 3D MRI 渲染（BraTS）；脑动脉瘤 TOF 模型导入 MRA 影像后自动重建血管瘤。", "kind": "real_3d"}
        if "cardiac" in mid or "acdc" in mid:
            return {"url": "/assets/public_samples/public_mri_acdc_cardiac_3d.png", "caption": "真实心脏短轴 MRI（ACDC 公开数据集）：右心室/左室心肌/左心室腔 3D 重建。", "kind": "real_3d"}
        if "vertebrae" in mid:
            return {"url": "/assets/public_samples/public_mri_abdomen_3d.png", "caption": "真实公开腹部/胸腰椎 3D MRI 实测（AMOS22 + TotalSegmentator MRI）。", "kind": "real_3d"}
        if "liver" in mid:
            return {"url": "/assets/public_samples/public_mri_abdomen_3d.png", "caption": "真实公开上腹部 3D MRI 实测（AMOS22 + TotalSegmentator MRI）。", "kind": "real_3d"}
        return {"url": "/assets/public_samples/public_mri_abdomen_3d.png", "caption": "真实公开 3D MRI 实测（AMOS22 腹部 MRI + TotalSegmentator MRI 30 器官立体建模）。", "kind": "real_3d"}

    # CT models — strictly matched organ previews
    if "lung_nodule" in mid or "lung_vessel" in mid or "pleural" in mid or "lnq" in mid:
        return {"url": "/assets/model_previews/lung_thorax.png", "caption": "真实胸部 3D 平滑解剖渲染（RibFrac10 薄层 CT · 双肺/气道/肺血管）。", "kind": "real_3d"}
    if "heart" in mid or "cads_551" in mid:
        return {"url": "/assets/model_previews/heart_vessels.png", "caption": "真实心脏与大血管 3D 平滑渲染（RibFrac10 薄层 CT · 主动脉/腔静脉/心脏）。", "kind": "real_3d"}
    if "synapse" in mid:
        return {"url": "/assets/public_samples/public_ct_synapse_3d.png", "caption": "真实公开 Synapse/BTCV 腹部 8 脏器 CT 3D 平滑渲染（肝/脾/双肾/胆囊/胰腺/胃/主动脉）。", "kind": "real_3d"}
    if "liver_segments" in mid:
        return {"url": "/assets/public_samples/public_ct_liver_segments_3d.png", "caption": "真实 CT 肝脏 Couinaud 八段（S1–S8）3D 平滑解剖渲染（TotalSegmentator 实测）。", "kind": "real_3d"}
    if "liver" in mid or "lits" in mid or "pancreas" in mid or "spleen" in mid or "cads_553" in mid:
        return {"url": "/assets/model_previews/liver_biliary.png", "caption": "真实肝胆胰脾 3D 平滑渲染（RibFrac10 薄层 CT · 肝/胆囊/脾/胰/胃）。", "kind": "real_3d"}
    if "kits" in mid or "kidney" in mid or "renal" in mid:
        return {"url": "/assets/public_samples/public_ct_kits23_3d.png", "caption": "真实 KiTS23 增强肾脏 CT 3D 渲染（双肾实质 + 肾肿瘤 + 肾囊肿）。", "kind": "real_3d"}
    if "rib" in mid or "vertebra" in mid or "hip" in mid or "cads_552" in mid or "cads_554" in mid or "cads_555" in mid:
        return {"url": "/assets/model_previews/spine_ribs.png", "caption": "真实骨骼/脊柱/肋骨 3D 平滑渲染（RibFrac10 薄层 CT）。", "kind": "real_3d"}
    if "head" in mid or "teeth" in mid or "cranio" in mid or "oculomotor" in mid or "cads_557" in mid or "cads_558" in mid:
        return {"url": "", "caption": "头颈/口腔/眼外肌精细模型权重已就绪；暂无本地头颈 CT 样例，导入头颈 CT 后自动生成三维渲染。", "kind": "unavailable"}
    if "muscle" in mid or "cads_559" in mid:
        return {"url": "/assets/model_previews/muscles.png", "caption": "真实躯干/骨盆肌群 3D 平滑渲染（RibFrac10 薄层 CT）。", "kind": "real_3d"}
    if "bleed" in mid or "ventricle" in mid or "brain" in mid:
        return {"url": "/assets/public_samples/public_mri_brats_3d.png", "caption": "真实脑部 3D 渲染参考；头颅 CT 模型导入头颅 CT 后自动运行。", "kind": "real_3d"}
    return {"url": "/assets/model_previews/whole_body.png", "caption": "真实全身多器官 3D 平滑解剖渲染（RibFrac10 薄层 CT · 92 结构实测）。", "kind": "real_3d"}


class LabelRegistry:
    """Single authoritative source of normalized bilingual sub-labels per model."""

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root).resolve()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._sub_maps: Dict[str, Dict[str, Any]] = {}
        self._load_subprojects()

    def _load_subprojects(self) -> None:
        sp_root = self.project_root / "subprojects"
        if not sp_root.exists():
            return
        for lm_p in sorted(sp_root.glob("*/label_map.json")):
            try:
                data = json.loads(lm_p.read_text(encoding="utf-8"))
                self._sub_maps[lm_p.parent.name] = data.get("tasks") or {}
            except Exception:
                continue

    def get_model_labels(self, model_entry: Dict[str, Any]) -> Dict[str, Any]:
        mid = str(model_entry.get("id") or "")
        if mid in self._cache:
            return self._cache[mid]

        sub = str(model_entry.get("subproject") or "")
        task = str(model_entry.get("task") or "")
        task_lookup = task
        if sub == "totalsegmentator":
            if task in ("total_v3", "total_v3_fast", "total_fast"):
                task_lookup = "total"
            elif task in ("total_mr_fast",):
                task_lookup = "total_mr"
        raw_map: Dict[str, Any] = {}
        if sub in self._sub_maps and task_lookup in self._sub_maps[sub]:
            raw_map = self._sub_maps[sub][task_lookup]
        elif sub == "totalsegmentator" and task_lookup in self._sub_maps.get("totalsegmentator", {}):
            raw_map = self._sub_maps["totalsegmentator"][task_lookup]

        labels: List[Dict[str, Any]] = []
        if raw_map:
            for lid_s, info in sorted(raw_map.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 9999):
                lid = int(lid_s) if str(lid_s).isdigit() else 0
                if lid <= 0:
                    continue
                if isinstance(info, dict):
                    key = str(info.get("key") or info.get("en") or f"label_{lid}")
                    en = str(info.get("en") or key)
                    zh = str(info.get("zh") or en)
                else:
                    key = en = zh = str(info)
                cat_id, cat_zh = classify_label_group(key, zh)
                labels.append({"id": lid, "key": key, "en": en, "zh": zh, "category": cat_id, "category_zh": cat_zh})
        elif mid in _SUPPLEMENTAL_LABELS:
            for lid, key, zh in _SUPPLEMENTAL_LABELS[mid]:
                cat_id, cat_zh = classify_label_group(key, zh)
                labels.append({"id": lid, "key": key, "en": key, "zh": zh, "category": cat_id, "category_zh": cat_zh})
        else:
            # Generic single-target fallback if no detailed dictionary exists
            cnt = int(model_entry.get("structures_count") or 1)
            t_label = str(model_entry.get("name") or task or mid)
            if cnt == 1:
                labels.append({"id": 1, "key": task or mid, "en": task or mid, "zh": t_label, "category": "other", "category_zh": "目标结构"})

        digest = hashlib.sha1(json.dumps(labels, ensure_ascii=False).encode("utf-8")).hexdigest()[:10]
        res = {"model": mid, "version": digest, "count": len(labels), "labels": labels}
        self._cache[mid] = res
        return res

    def build_modality_catalog(self, models: List[Dict[str, Any]], modality: str) -> Dict[str, Any]:
        """
        Return a flat, family-grouped catalog for a single modality page (CT / MRI / US),
        complete with EVERY model's sub-labels (with numeric ID + canonical overlap key)
        and official published benchmark Dice scores for automatic overlap priority ranking.
        """
        mod_norm = (modality or "ct").strip().lower()
        if mod_norm in ("mr", "mri"):
            mod_norm = "mri"
        elif mod_norm not in ("ct", "us"):
            mod_norm = "ct"

        def _matches_mod(m: Dict[str, Any]) -> bool:
            mm = str(m.get("modality") or "CT").upper()
            mid = str(m.get("id") or "").lower()
            if mid == "custom_nnunet_template":
                return False
            if mod_norm == "ct":
                return "CT" in mm
            if mod_norm == "mri":
                return "MR" in mm or mid.endswith("_mr")
            return mm == "US" or mid.startswith("us_")

        family_order = [
            ("totalsegmentator", "TotalSegmentator", "开源临床全身与亚专科基准生态（1.5mm 高清 / MRI 50器官 / 亚专科）"),
            ("cads", "CADS", "多中心大规模 CT 临床全身解剖分割套件（22,022 例预训练）"),
            ("monai", "MONAI Model Zoo", "NVIDIA MONAI 官方公开医学影像分割权重库"),
            ("other", "其他公开模型 (nnU-Net / ONNX / 超声)", "公开挑战赛与轻量 ONNX 推理模型"),
        ]
        buckets: Dict[str, List[Dict[str, Any]]] = {fid: [] for fid, _, _ in family_order}

        for m in models:
            if not _matches_mod(m):
                continue
            mid = str(m.get("id") or "")
            eng = str(m.get("engine") or "").lower()
            sub = str(m.get("subproject") or "").lower()
            if eng == "totalsegmentator" or sub == "totalsegmentator" or mid.startswith("ts_"):
                fam = "totalsegmentator"
            elif eng == "cads" or sub == "cads" or mid.startswith("cads_"):
                fam = "cads"
            elif eng == "monai" or sub == "monai" or mid.startswith("monai_"):
                fam = "monai"
            else:
                fam = "other"

            bm = get_model_benchmark(m)
            lmeta = self.get_model_labels(m)
            flat_labels = []
            for item in lmeta.get("labels") or []:
                ckey = canonical_anatomy_key(item.get("key") or "", item.get("en") or "")
                flat_labels.append({
                    "id": int(item.get("id") or 0),
                    "key": item.get("key") or "",
                    "canonical": ckey,
                    "zh": item.get("zh") or item.get("en") or item.get("key") or "",
                    "en": item.get("en") or item.get("key") or "",
                })

            buckets[fam].append({
                "id": mid,
                "name": m.get("name") or mid,
                "task": m.get("task") or mid,
                "family": fam,
                "engine": m.get("engine") or "",
                "modality": m.get("modality") or mod_norm.upper(),
                "installed": bool(m.get("installed")),
                "status_tier": m.get("status_tier") or "community_slot",
                "status_label": m.get("status_label") or "",
                "vram_gb": m.get("vram_gb") or 4,
                "benchmark_dice": bm["dice"],
                "benchmark_score": bm["rank_score"],
                "benchmark_source": bm["source"],
                "train_n": bm["train_n"],
                "training_data": m.get("training_data") or "",
                "validation_data": m.get("validation_data") or "",
                "cohort_tier": m.get("cohort_tier") or "",
                "metrics": m.get("metrics") or "",
                "training_log": m.get("training_log") or "",
                "label_count": len(flat_labels),
                "labels": flat_labels,
            })

        families_out = []
        total_models = 0
        total_labels = 0
        for fid, ftitle, fdesc in family_order:
            mlist = buckets[fid]
            if not mlist:
                continue
            # Sort: installed first, then highest official benchmark rank_score, then larger label count
            mlist.sort(key=lambda x: (0 if x["installed"] else 1, -float(x["benchmark_score"]), -int(x["label_count"]), x["id"]))
            total_models += len(mlist)
            total_labels += sum(int(x["label_count"]) for x in mlist)
            families_out.append({
                "id": fid,
                "title": ftitle,
                "description": fdesc,
                "model_count": len(mlist),
                "models": mlist,
            })

        return {
            "modality": mod_norm,
            "total_models": total_models,
            "total_labels": total_labels,
            "families": families_out,
        }


# Authoritative published benchmark Dice scores & training cohort sizes for cross-model overlap priority.
# Only verified upstream published metrics are assigned a numeric Dice; models without a single
# published aggregate Dice remain `dice=None` and rank conservatively below verified benchmarks.
_MODEL_BENCHMARK_TABLE: Dict[str, Tuple[Optional[float], Optional[int], str]] = {
    "ts_total": (0.943, 1830, "TotalSegmentator v3 官方基准 (1,830 例 · 1.5mm HD)"),
    "ts_total_mr": (0.839, 1088, "TotalSegmentator MRI (Radiology 2025, 1,088 例)"),
    "ts_liver_segments": (0.897, 570, "Nicoli et al. JIIM 2025/2026 CT 肝八段 Dice 0.897"),
    "ts_liver_segments_mr": (0.847, 120, "Nicoli et al. JIIM 2025/2026 MRI 肝八段 Dice 0.847"),
    "ts_liver_lesions": (0.658, 842, "Nicoli et al. CT 肝病灶 Dice 0.658 (842 例)"),
    "ts_liver_lesions_mr": (0.337, 750, "Nicoli et al. MRI 肝病灶 Dice 0.337 (750 例)"),
    "ts_liver_vessels": (0.730, 303, "MSD Task008 肝脉管/病灶 (303 例)"),
    "ts_pleural_pericard_effusion": (0.750, 600, "TotalSegmentator thoraxCT 积液 (600 例)"),
    "ts_lung_vessels": (None, 282, "TotalSegmentator SkeletonRecall 肺血管/气道 (282 例)"),
    "ts_lung_nodules": (None, 1352, "TotalSegmentator lung_nodules (1,352 例)"),
    "nnunet_lidc_nodules": (0.517, 1010, "MIC-DKFZ nnU-Net ResEncM LIDC-IDRI 5折 CV Dice 0.517 (1,010 例)"),
    "nnunet_msd_lung": (0.683, 63, "MIC-DKFZ nnU-Net MSD-Lung 5折 CV Dice 0.683 (63 例)"),
    "nnunet_nsclc_radiomics": (0.636, 503, "MIC-DKFZ nnU-Net ResEncM NSCLC-Radiomics 5折 CV Dice 0.636 (503 例)"),
    "ts_kidney_cysts": (None, 501, "TotalSegmentator 专用肾囊肿模型 (501 例)"),
    "ts_vertebrae_mr": (None, 1076, "TotalSegmentator MRI 25 椎体 (1,076 例)"),
    "ts_body": (0.970, 1559, "TotalSegmentator 体表轮廓 (1,559 例)"),
    "monai_spleen_ct": (0.961, 61, "MONAI Model Zoo MSD Spleen 官方 Dice 0.961"),
    "monai_wholebody_ct": (0.800, 1024, "MONAI WholeBody CT Bundle 官方基准 0.800"),
    "monai_pancreas_ct": (0.620, 282, "MONAI DiNTS MSD Pancreas 官方 README Mean Dice 0.62"),
    "monai_renal_cect": (0.785, 41, "MONAI Renal CECT 官方验证 Mean Dice 0.7845 (41 例)"),
    "monai_renal_unest": (0.852, 300, "MONAI UNEST RenalSeg 官方验证 Mean Dice 0.8523"),
    "monai_brats_mri": (0.852, 242, "MONAI BraTS 2018 官方验证 Mean Dice 0.8518"),
    "monai_whole_brain_mri": (0.745, 45, "MONAI UNEST Whole-Brain 133 脑区 (45 例)"),
    "monai_prostate_mri": (0.810, 158, "MONAI Prostate158 测试集 TZ 0.876 / PZ 0.742"),
    "monai_btcv_swin_unetr": (0.820, 30, "MONAI SwinUNETR BTCV 13 脏器 Mean Dice 0.82"),
    "monai_pediatric_abdomen_ct": (0.900, 421, "MONAI CCHMC 儿童腹部 CT TotalSeg 测试 Dice 0.90"),
    "kits23_kidney_tumor": (0.722, 416, "Hugging Face KiTS23 nnU-Net v2 73 例测试 Dice 0.722"),
    "nnunet_brats2020_368": (0.885, 368, "nnU-Net v2 BraTS 2020 本地公开权重 (368 例)"),
    "nnunet_synapse_180": (0.850, 18, "nnU-Net v2 Synapse 8 脏器小样本本地权重 (18 例)"),
    "us_camus_cardiac": (0.945, 500, "Augmented-CAMUS arXiv:2502.20100 Table 3 (LV Dice 0.943-0.946)"),
    "us_camus_nnunet_echogains": (0.946, 10800, "EchoGAINS nnU-Net 2D CAMUS (10,800 帧, CV 0.988)"),
    "us_echonet_dynamic": (0.920, 10030, "EchoNet-Dynamic Nature 2020 (10,030 视频, LV Dice 0.92)"),
    "us_busi_breast": (0.759, 780, "BUSI U-Net ResNet34 ONNX (780 帧, Test Dice 0.759)"),
    "us_ultrasam_fetal_abdomen": (0.942, 300, "Dawa Health UltraSam 胎儿腹部 (Dice 0.9421 / IoU 0.8929)"),
    "us_ultrasam_us43d": (None, 280000, "UltraSam US-43d (>280,000 超声图像, arXiv:2411.16222)"),
    "us_medsam2_heart": (None, 10000, "WangLab MedSAM 2 心脏超声专用基础模型"),
    "us_laborview_obstetric": (None, 500, "LaborView MobileViT-S 产科超声 ONNX (Apache-2.0)"),
    "us_breast_nnunet_candidate": (None, 780, "BUSI nnU-Net 2D 候选 (10 epochs)"),
    "us_pocus_aorta": (None, 100, "POCUS 主动脉超声 YOLOv8-seg 候选"),
    "mri_brainssl_tumor": (None, 484, "BrainSSL 3D MRI 自监督双侧 U-Net ONNX (MSD 484 例)"),
}


def get_model_benchmark(m: Dict[str, Any]) -> Dict[str, Any]:
    import re as _re

    mid = str(m.get("id") or "")
    if mid in _MODEL_BENCHMARK_TABLE:
        dice, n_tr, src = _MODEL_BENCHMARK_TABLE[mid]
    elif mid.startswith("cads_"):
        dice, n_tr, src = (0.858, 22022, "CADS 22,022 例多中心 CT 全 167 结构均值 Dice 0.858")
    elif mid.startswith("ts_"):
        dice, n_tr, src = (None, None, str(m.get("metrics") or "TotalSegmentator 亚专科权重"))
    else:
        dice, n_tr, src = (None, None, str(m.get("metrics") or "公开权重"))

    if n_tr is None:
        td_txt = str(m.get("training_data") or "")
        m_num = (
            _re.search(r"numTraining\s*=\s*([\d,]+)", td_txt)
            or _re.search(r"([\d,]+)\s*(?:例|张|帧|套|病例)\s*(?:弱标注|精标|用于)?\s*训练", td_txt)
            or _re.search(r"训练(?:集)?[^\d，。,;；]{0,6}([\d,]+)", td_txt)
            or _re.search(r"(?:约|>|共|含)?\s*([\d,]+)\s*(?:例|张|帧|套|病例)", td_txt)
        )
        if m_num:
            try:
                parsed_n = int(m_num.group(1).replace(",", ""))
                if parsed_n > 0:
                    n_tr = parsed_n
            except Exception:
                pass

    # Composite tie-breaker score: published Dice primary, log training-set scale tiny secondary
    base = float(dice) if dice is not None else 0.72
    bonus = 0.004 * min(5.0, float(len(str(n_tr or 0)))) if n_tr else 0.0
    installed_bonus = 0.015 if m.get("installed") else 0.0
    return {
        "dice": dice,
        "train_n": n_tr,
        "source": src,
        "rank_score": round(base + bonus + installed_bonus, 4),
    }


_CANONICAL_ALIASES: Dict[str, str] = {
    "right_kidney": "kidney_right",
    "left_kidney": "kidney_left",
    "kidney_r": "kidney_right",
    "kidney_l": "kidney_left",
    "liver_parenchyma": "liver",
    "ivc": "inferior_vena_cava",
    "svc": "superior_vena_cava",
    "bladder": "urinary_bladder",
    "heart_myocardium": "heart",
    "myocardium": "heart",
    "portal_and_splenic_vein": "portal_vein_and_splenic_vein",
    "adrenal_right": "adrenal_gland_right",
    "adrenal_left": "adrenal_gland_left",
    "right_adrenal_gland": "adrenal_gland_right",
    "left_adrenal_gland": "adrenal_gland_left",
    "thyroid": "thyroid_gland",
    "necrotic_tumor_core": "brats_ncr",
    "ncr": "brats_ncr",
    "peritumoral_edema": "brats_ed",
    "edema": "brats_ed",
    "ed": "brats_ed",
    "enhancing_tumor": "brats_et",
    "et": "brats_et",
    "lv_cavity": "cardiac_lv_cavity",
    "lv_myocardium": "cardiac_lv_myocardium",
    "lung_nodule": "lung_nodules",
    "pulmonary_nodule": "lung_nodules",
    "renal_cyst": "kidney_cyst",
    "kidney_cysts": "kidney_cyst",
    "renal_tumor": "kidney_tumor",
    "liver_lesion": "liver_tumor",
    "liver_lesions": "liver_tumor",
}


def canonical_anatomy_key(key: str, en: str = "") -> str:
    """Normalize organ/lesion keys across TotalSegmentator, CADS, MONAI, and nnU-Net for overlap detection."""
    raw = (key or en or "").strip().lower()
    raw = re.sub(r"[^a-z0-9_]+", "_", raw).strip("_")
    if raw in _CANONICAL_ALIASES:
        return _CANONICAL_ALIASES[raw]
    # Normalize `vertebrae_l1` / `vertebra_l1` -> `vertebrae_l1`
    raw = re.sub(r"^vertebra_([ctls]\d+)$", r"vertebrae_\1", raw)
    # Normalize `right_<organ>` -> `<organ>_right` and `left_<organ>` -> `<organ>_left`
    m_side = re.match(r"^(left|right)_(.+)$", raw)
    if m_side:
        cand = f"{m_side.group(2)}_{m_side.group(1)}"
        return _CANONICAL_ALIASES.get(cand, cand)
    return raw
