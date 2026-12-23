from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data_process import brats


DATASET = "BraTS-2023-SSA"
MAX_LABEL = 3
SOURCES = (
    ("challenge_training", "ASNR-MICCAI-BraTS2023-SSA-Challenge-TrainingData_V2", True),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Convert the BraTS-2023-SSA sources on their canonical MRI grid."""
    return brats.run(argv, DATASET, SOURCES, MAX_LABEL)


if __name__ == "__main__":
    main()
