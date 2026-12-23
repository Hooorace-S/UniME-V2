from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data_process import brats


DATASET = "BraTS-2023-GLI"
MAX_LABEL = 3
SOURCES = (
    ("challenge_training", "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData", True),
    (
        "challenge_validation",
        "ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData",
        False,
    ),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Convert the BraTS-2023-GLI sources on their canonical MRI grid."""
    return brats.run(argv, DATASET, SOURCES, MAX_LABEL)


if __name__ == "__main__":
    main()
