from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data_process import brats


DATASET = "BraTS-2025-GLI"
MAX_LABEL = 4
SOURCES = (
    ("postoperative_additional_training", "training_data_additional", True),
    ("postoperative_training", "training_data1_v2", True),
    ("postoperative_validation", "validation_data", False),
    ("preoperative_training", "BraTS2025-GLI-PRE-Challenge-TrainingData", True),
    ("preoperative_validation", "BraTS2025-GLI-PRE-Challenge-ValidationData", False),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Convert the BraTS-2025-GLI sources on their canonical MRI grid."""
    return brats.run(argv, DATASET, SOURCES, MAX_LABEL)


if __name__ == "__main__":
    main()
