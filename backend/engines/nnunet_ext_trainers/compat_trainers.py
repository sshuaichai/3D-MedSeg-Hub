"""
Inference-compatible nnU-Net v2 external trainer shims for 3D MedSeg Hub.

Several official TotalSegmentator v2/v3 public weights (e.g. lung_vessels,
coronary_arteries, MOSAIC, DiceTopK10) were trained with newer nnU-Net v2
loss/schedule subclasses that may not exist in older local `nnunetv2` installs.
At inference time `nnUNetPredictor` only reads `build_network_architecture` and
mirroring/deep-supervision settings from the trainer class, so subclassing
`nnUNetTrainer` / `nnUNetTrainerNoMirroring` safely enables inference via the
official `nnUNet_extTrainer` discovery hook without mutating site-packages.
"""

from __future__ import annotations

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

try:
    from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import (
        nnUNetTrainerNoMirroring,
    )
except Exception:  # pragma: no cover - fallback if variant path differs
    nnUNetTrainerNoMirroring = nnUNetTrainer


class nnUNetTrainerSkeletonRecall(nnUNetTrainer):
    """Skeleton Recall loss trainer (training-only loss override; identical inference arch)."""


class nnUNetTrainerDiceTopK10Loss_2000epochs(nnUNetTrainer):
    """Dice+TopK10 2000-epoch trainer (training-only loss/schedule; identical inference arch)."""


class nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring(nnUNetTrainerNoMirroring):
    """MOSAIC 1000-epoch quarter-LR no-mirroring trainer (identical inference arch, no flip TTA)."""


class nnUNetTrainerDiceCELoss_noSmooth(nnUNetTrainer):
    """DiceCE no-smooth loss trainer (MIC-DKFZ LIDC-IDRI; training-only loss override, identical inference arch)."""
