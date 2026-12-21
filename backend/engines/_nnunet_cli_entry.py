"""
Windows-safe CLI entry wrapper for nnU-Net v2 prediction.
Using a real `.py` script with `if __name__ == "__main__":` avoids Windows
`multiprocessing.spawn` deadlocks that occur with `python -c ...`.
"""

from __future__ import annotations

import multiprocessing


if __name__ == "__main__":
    multiprocessing.freeze_support()
    from nnunetv2.inference.predict_from_raw_data import predict_entry_point

    predict_entry_point()
