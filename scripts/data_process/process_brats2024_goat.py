from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data_process import brats


DATASET = "BraTS-2024-GoAT"
MAX_LABEL = 3
SOURCES = (
    (
        "challenge_training_labeled",
        "MICCAI2024-BraTS-GoAT-TrainingData-With-GroundTruth",
        True,
    ),
    (
        "challenge_training_unlabeled",
        "MICCAI2024-BraTS-GoAT-TrainingData-WithOut-GroundTruth",
        False,
    ),
    ("challenge_validation", "MICCAI2024-BraTS-GoAT-ValidationData", False),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Convert the BraTS-2024-GoAT sources on their canonical MRI grid."""
    return brats.run(argv, DATASET, SOURCES, MAX_LABEL)


if __name__ == "__main__":
    main()
