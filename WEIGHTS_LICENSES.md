# Public Model Weights, Sources & Licenses (`WEIGHTS_LICENSES.md`)

**3D MedSeg Hub** does **not** commit binary model weights into Git and does **not** bundle any private or unpublished hospital datasets. All integrated models are trained on public datasets and downloaded on demand (with SHA-256 verification and atomic staging) into the isolated `weights/` directory when the user clicks **Download** or **Run Segmentation**.

> **Clinical & Legal Disclaimer**: All models and outputs are provided strictly for **research, education, and clinical decision-support reference**. They are **not** cleared as standalone medical devices (FDA/CE/NMPA). Users must comply with each upstream model's license terms (including non-commercial `NC` and share-alike `SA` clauses where applicable).

---

## 1. GitHub Releases Hosted Adapted Public Weights (`weights-v1.0`)

Hosted at [Releases (`weights-v1.0`)](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-v1.0) so one-click inference auto-downloads complete, ready-to-run nnU-Net v2 packages (`plans.json` + `dataset.json` + `checkpoint_final.pth` + `LICENSE.txt`):

| Model ID | Modality & Target | Asset | License | Upstream Source & Public Dataset |
| :--- | :--- | :--- | :--- | :--- |
| `kits23_kidney_tumor` | CT · Kidney / Tumor / Cyst | `Dataset220_KiTS23.segpkg.zip` | **CC-BY-NC-SA-4.0** | [abhishek1402/project23d-kits23-nnunet](https://huggingface.co/abhishek1402/project23d-kits23-nnunet) · KiTS23 (n=489) |
| `nnunet_synapse_180` | CT · Abdominal 8 Organs | `Dataset180_Synapse.segpkg.zip` | **CC-BY-4.0** | [Synapse/BTCV](https://www.synapse.org/#!Synapse:syn3193805) · nnU-Net v2 (`Apache-2.0`) |
| `nnunet_brats2020_368` | MRI · Brain Glioma (3 Subregions) | `Dataset368_BraTS2020.segpkg.zip` | **CC-BY-4.0** | [BraTS 2020](https://www.med.upenn.edu/cbica/brats2020/) (n=368) · nnU-Net v2 (`Apache-2.0`) |
| `us_breast_nnunet_candidate` | US · Breast Lesion (2D nnU-Net) | `Dataset101_Breast_US.segpkg.zip` | **MIT** | [veyselozdemir/nnUNet-Breast-Cancer-Ultrasound](https://huggingface.co/veyselozdemir/nnUNet-Breast-Cancer-Ultrasound) · BUSI |
| `us_camus_nnunet_echogains` | US · Cardiac LV / Myo / LA | `Dataset405_CAMUS_EchoGAINS.segpkg.zip` | **CC-BY-SA-4.0** | [gillesvdv/nnU-Net_CAMUS_EchoGAINS](https://huggingface.co/gillesvdv/nnU-Net_CAMUS_EchoGAINS) · CAMUS (n=500) |

---

## 2. GitHub Releases Public Backup Mirror (`weights-backup-v1.0`, 22 Models)

Hosted at [Releases (`weights-backup-v1.0`)](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-backup-v1.0) as a verified SHA-256 fallback mirror for collected public academic weights. When primary upstream download fails inside **3D MedSeg Hub**, `WeightManager` automatically switches to `backup_download_url`, verifies `backup_sha256`, and atomically installs the package into the isolated `weights/` directory (every archive embeds `LICENSE.txt` and `segpkg_manifest.json`):

| Model ID | Modality & Target | Asset (`weights-backup-v1.0`) | Size (MB) | License |
| :--- | :--- | :--- | ---: | :--- |
| `nnunet_msd_lung` | CT · Lung Cancer / Large Nodule (MSD Task006) | `nnunet_msd_lung_backup_v1.0.segpkg.zip` | 172.2 | **Apache-2.0** |
| `nnunet_lidc_nodules` | CT · Lung Nodules (LIDC-IDRI n=1,010) | `nnunet_lidc_nodules_backup_v1.0.segpkg.zip` | 568.9 | **Apache-2.0** |
| `nnunet_nsclc_radiomics` | CT · NSCLC Radiomics (n=422) | `nnunet_nsclc_radiomics_backup_v1.0.segpkg.zip` | 569.6 | **Apache-2.0** |
| `mri_brainssl_tumor` | MRI · BrainSSL Glioma (ONNX) | `mri_brainssl_tumor_backup_v1.0.segpkg.zip` | 38.3 | **CC-BY-SA-4.0** |
| `us_busi_breast` | US · Breast Lesion (BUSI UNet ONNX) | `us_busi_breast_backup_v1.0.segpkg.zip` | 86.5 | **MIT** |
| `us_camus_cardiac` | US · Cardiac LV/Myo (Augmented CAMUS ONNX) | `us_camus_cardiac_backup_v1.0.segpkg.zip` | 118.7 | **MIT** |
| `us_echonet_dynamic` | US · EchoNet-Dynamic LV (n=10,030) | `us_echonet_dynamic_backup_v1.0.segpkg.zip` | 141.2 | **MIT** |
| `us_laborview_obstetric` | US · Obstetric Pubic Symphysis & Fetal Head | `us_laborview_obstetric_backup_v1.0.segpkg.zip` | 19.2 | **Apache-2.0** |
| `us_ultrasam_us43d` | US · UltraSAM Universal Foundation (US-43d) | `us_ultrasam_us43d_backup_v1.0.segpkg.zip` | 363.5 | **CC-BY-NC-SA-4.0** |
| `us_medsam2_heart` | US · MedSAM2 Cardiac Ultrasound | `us_medsam2_heart_backup_v1.0.segpkg.zip` | 148.8 | **CC-BY-SA-4.0** |
| `us_ultrasam_fetal_abdomen` | US · UltraSAM Fetal Abdomen | `us_ultrasam_fetal_abdomen_backup_v1.0.segpkg.zip` | 357.7 | **AGPL-3.0** |
| `us_pocus_aorta` | US · POCUS Abdominal Aorta | `us_pocus_aorta_backup_v1.0.segpkg.zip` | 6.4 | **Apache-2.0** |
| `monai_brats_mri` | MRI · BraTS Brain Tumor (MONAI Zoo) | `monai_brats_mri_backup_v1.0.segpkg.zip` | 36.0 | **CC BY 4.0** |
| `monai_spleen_ct` | CT · Spleen Segmentation (MONAI Zoo) | `monai_spleen_ct_backup_v1.0.segpkg.zip` | 36.9 | **Apache-2.0** |
| `monai_renal_cect` | CT · Renal Structures CECT (MONAI Zoo) | `monai_renal_cect_backup_v1.0.segpkg.zip` | 72.4 | **Apache-2.0** |
| `monai_wholebody_ct` | CT · Whole-Body 104 Structures (MONAI Zoo) | `monai_wholebody_ct_backup_v1.0.segpkg.zip` | 143.5 | **Apache-2.0** |
| `monai_pediatric_abdomen_ct` | CT · Pediatric Abdominal Organs (MONAI Zoo) | `monai_pediatric_abdomen_ct_backup_v1.0.segpkg.zip` | 200.4 | **Apache-2.0** |
| `monai_btcv_swin_unetr` | CT · BTCV 13 Organs SwinUNETR (MONAI Zoo) | `monai_btcv_swin_unetr_backup_v1.0.segpkg.zip` | 244.5 | **Apache-2.0** |
| `monai_prostate_mri` | MRI · Prostate Zonal Anatomy (MONAI Zoo) | `monai_prostate_mri_backup_v1.0.segpkg.zip` | 291.6 | **Apache-2.0** |
| `monai_whole_brain_mri` | MRI · Whole-Brain 133 Structures UNesT (MONAI Zoo) | `monai_whole_brain_mri_backup_v1.0.segpkg.zip` | 332.8 | **Apache-2.0** |
| `monai_renal_unest` | CT · Renal Cortex/Medulla UNesT (MONAI Zoo) | `monai_renal_unest_backup_v1.0.segpkg.zip` | 333.4 | **Apache-2.0** |
| `monai_pancreas_ct` | CT · Pancreas & Tumor DiNTS (MONAI Zoo) | `monai_pancreas_ct_backup_v1.0.segpkg.zip` | 1,056.6 | **Apache-2.0** |

---

## 3. Official Upstream Auto-Downloaded Ecosystems

| Ecosystem / Subproject | Models | Download Source | License |
| :--- | :--- | :--- | :--- |
| **TotalSegmentator v3 / v2** | 30 CT & MRI tasks (117 whole-body CT, 50/57 MRI, lung nodules, liver segments/vessels/lesions, head & neck, vertebrae, etc.) | Official TotalSegmentator GitHub / Zenodo (auto-fetched via `totalseg_builtin`) | **Apache-2.0** (code) / **CC-BY-4.0** (public weights) |
| **CADS (167 Structures)** | 9 CT multi-organ / OAR / brain / SAROS tasks (`cads_551`–`cads_559`) | [murong-xu/CADS](https://github.com/murong-xu/CADS/releases) | **CC-BY-4.0** |
| **MIC-DKFZ nnU-Net v2 Official** | `nnunet_lidc_nodules` (LIDC-IDRI n=1,010), `nnunet_msd_lung` (MSD Task006), `nnunet_nsclc_radiomics` (NSCLC-Radiomics n=422) | [MIC-DKFZ Hugging Face](https://huggingface.co/MIC-DKFZ) | **Apache-2.0** |
| **MONAI Model Zoo** | 10 CT & MRI bundles (Whole-Body CT, Pancreas, Spleen, Renal CECT/UNEST, Prostate MRI, BraTS MRI, Pediatric CT, Whole-Brain 133) | [Project-MONAI/model-zoo](https://github.com/Project-MONAI/model-zoo) & [MONAI Hugging Face](https://huggingface.co/MONAI) | **Apache-2.0** / **CC-BY-4.0** |
| **Public Ultrasound & BrainSSL ONNX/PyTorch** | `us_busi_breast` (`MIT`), `us_camus_cardiac` (`MIT`), `us_echonet_dynamic` (`MIT`), `us_laborview_obstetric` (`Apache-2.0`), `us_pocus_aorta` (`Apache-2.0`), `us_ultrasam_us43d` (`CC-BY-NC-SA-4.0`), `us_medsam2_heart` (`CC-BY-SA-4.0`), `us_ultrasam_fetal_abdomen` (`AGPL-3.0`), `mri_brainssl_tumor` (`CC-BY-SA-4.0`) | Official Hugging Face / S3 upstream repositories (see `registry/models.json`) | Per-model upstream license |

Every model's full training cohort size, validation metrics, and upstream URL are transparently listed inside [`registry/models.json`](registry/models.json) and displayed directly in the desktop UI.
