from __future__ import annotations

import dataclasses


MODALITY_ORDER = ("FLAIR", "T1ce", "T1", "T2")
NUM_MODALITIES = len(MODALITY_ORDER)
# Insertion order fixes both the sampled mask indices and the columns of evaluation reports.
MASK_BY_NAME: dict[str, tuple[bool, bool, bool, bool]] = {
    "T2": (False, False, False, True),
    "T1ce": (False, True, False, False),
    "T1": (False, False, True, False),
    "FLAIR": (True, False, False, False),
    "T1ce-T2": (False, True, False, True),
    "T1ce-T1": (False, True, True, False),
    "FLAIR-T1": (True, False, True, False),
    "T1-T2": (False, False, True, True),
    "FLAIR-T2": (True, False, False, True),
    "FLAIR-T1ce": (True, True, False, False),
    "FLAIR-T1ce-T1": (True, True, True, False),
    "FLAIR-T1-T2": (True, False, True, True),
    "FLAIR-T1ce-T2": (True, True, False, True),
    "T1ce-T1-T2": (False, True, True, True),
    "ALL": (True, True, True, True),
}
MASK_NAMES = tuple(MASK_BY_NAME)
MASKS = tuple(MASK_BY_NAME.values())
_NAMES_BY_TOKEN = {
    name.casefold().replace("-", ""): name
    for name in (
        "BraTS-2023-GLI",
        "BraTS-2023-SSA",
        "BraTS-2024-GLI",
        "BraTS-2024-GoAT",
        "BraTS-2025-GLI",
        "BraTS-2025-MET",
        "UCSF-PDGM",
    )
}


@dataclasses.dataclass(frozen=True, slots=True)
class DatasetSpec:
    """
    Describe a dataset's identity, label encoding, and reported Dice regions.

    Args:
        name (str): Physical dataset directory name.
        num_classes (int): Segmentation output width, including background.
        trainable (bool): Whether the dataset supports training.
        class_names (tuple[str, ...]): Foreground class names in integer-label order.
        metric_names (tuple[str, ...]): Ordered reported Dice-region names.
        regions (dict[str, tuple[int, ...]]): Region names mapped to canonical integer labels.
    """

    name: str
    num_classes: int
    trainable: bool
    class_names: tuple[str, ...]
    metric_names: tuple[str, ...]
    regions: dict[str, tuple[int, ...]]

    @property
    def supervision_regions(self) -> tuple[tuple[int, ...], ...]:
        """Return the canonical label sets in sigmoid channel order."""
        return tuple(
            self.regions[name]
            for name in ("WT", "TC", "ET", "RC")
            if name in self.regions
        )

    @property
    def test_list(self) -> str:
        """Return the canonical held-out list for an internal or external cohort."""
        return "test.txt" if self.trainable else "zero_shot_test.txt"


def find_dataset_spec(dataset: str) -> DatasetSpec | None:
    """Resolve a physical name, dataset key, or alias, allowing unregistered local datasets."""

    token = "".join(c for c in dataset.casefold() if c.isalnum())
    name = _NAMES_BY_TOKEN.get(token)
    if name is None:
        return None
    if name in {"BraTS-2024-GLI", "BraTS-2025-GLI", "BraTS-2025-MET"}:
        class_names = ("NETC", "SNFH", "ET", "RC")
    elif name == "UCSF-PDGM":
        class_names = ("NETC", "SNFH", "ET")
    elif name == "BraTS-2024-GoAT":
        class_names = (
            "Non-enhancing/necrotic tumor-core component",
            "Surrounding FLAIR-hyperintense component",
            "ET",
        )
    else:
        class_names = ("NETC/NCR", "SNFH/edema", "ET")
    regions = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}
    if name == "BraTS-2025-MET":
        regions["RC"] = (4,)
    elif "RC" in class_names:
        regions.update(NETC=(1,), SNFH=(2,), RC=(4,))
    return DatasetSpec(
        name=name,
        num_classes=1 + len(class_names),
        trainable=name not in {"UCSF-PDGM", "BraTS-2023-SSA"},
        class_names=class_names,
        metric_names=tuple(regions),
        regions=regions,
    )


def get_dataset_spec(dataset: str) -> DatasetSpec:
    """Require a registered dataset for configuration, label decoding, and reporting."""

    spec = find_dataset_spec(dataset)
    if spec is None:
        raise ValueError(
            f"Unknown dataset {dataset!r}; expected one of {', '.join(_NAMES_BY_TOKEN.values())}"
        )
    return spec
