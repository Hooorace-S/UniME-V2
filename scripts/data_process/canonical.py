from __future__ import annotations

import contextlib
import fcntl
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

CHANNEL_ORDER = ("t2f", "t1c", "t1n", "t2w")
MODALITY_NAMES = ("FLAIR", "T1ce", "T1", "T2")


@dataclass
class Case:
    """
    Describe one discovered scan and optional experiment metadata.

    Args:
        original_name (str): Raw scan identifier, including its time point.
        name (str): Output basename, initially the raw identifier.
        source_directory (str): Extraction directory name.
        role (str): Official release role.
        files (dict[str, Path]): Canonical modality tokens and optional seg mapped to input files.
        metadata (dict[str, Any]): Optional patient, group, site, tumor, and subset fields.
    """

    original_name: str
    name: str
    source_directory: str
    role: str
    files: dict[str, Path]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def labeled(self) -> bool:
        """Whether this scan has a source segmentation."""
        return "seg" in self.files


def safe_name(name: object) -> str:
    """
    Reject path-like output names and names that cannot form one split-list entry.

    Args:
        name (object): Proposed raw or processed case identifier.

    Returns:
        str: The identifier unchanged when it is a safe basename.

    Raises:
        ValueError: The value is not a single nonempty string suitable for use as a filename.
    """
    if (
        not isinstance(name, str)
        or name in {".", ".."}
        or name != name.strip()
        or len(name.splitlines()) != 1
        or any(c in name for c in "/\\\x00")
    ):
        raise ValueError(f"Invalid case identifier: {name!r}")
    return name


def discover_sources(
    raw_root: Path,
    overrides: Sequence[str],
    *,
    source_specs: Sequence[tuple[str, str, bool]],
) -> list[tuple[str, Path, bool]]:
    """
    Find known extraction roots or explicitly selected source directories.

    Args:
        raw_root (Path): Resolved extraction parent, optionally containing raw_data/.
        overrides (Sequence[str]): Optional unique ROLE=PATH overrides for the declared source roles.
        source_specs (Sequence[tuple[str, str, bool]]): Role, extraction directory and label requirement for each source.

    Returns:
        list[tuple[str, Path, bool]]: Available source roles, resolved extraction directories, and label requirements.

    Raises:
        ValueError: Source roles, directories, or containment overlap are invalid, or no source exists.
    """
    specs = {role: (directory, labeled) for role, directory, labeled in source_specs}
    explicit: dict[str, Path] = {}
    for value in overrides:
        role, _, path = value.partition("=")
        if not path or role not in specs or role in explicit:
            raise ValueError(
                f"--source expects one unique ROLE=PATH; roles: {', '.join(specs)}"
            )
        explicit[role] = Path(path).expanduser().resolve(strict=True)
    base = raw_root / "raw_data" if (raw_root / "raw_data").is_dir() else raw_root
    sources = []
    for role, (directory, labeled) in specs.items():
        candidate = explicit.get(
            role, base if base.name == directory else base / directory
        )
        if candidate.is_dir():
            sources.append((role, candidate.resolve(strict=True), labeled))
        elif role in explicit:
            raise ValueError(f"Source is not a directory: {candidate}")
    if not sources:
        raise ValueError(
            f"No extracted sources found under {raw_root}; use --source ROLE=PATH if renamed"
        )
    paths = [path for _, path, _ in sources]
    if len(paths) != len(set(paths)) or any(
        a in b.parents for a in paths for b in paths
    ):
        raise ValueError(
            "Source directories must be distinct and must not contain one another"
        )
    return sources


def discover_cases(
    sources: Sequence[tuple[str, Path, bool]],
    excluded: set[str],
    *,
    allow_missing_exclusions: bool = False,
) -> tuple[list[Case], list[dict[str, str]]]:
    """
    Collect complete scans without following source files outside their extraction root.

    Args:
        sources (Sequence[tuple[str, Path, bool]]): Source roles, resolved extraction roots, and label requirements.
        allow_missing_exclusions (bool): Allow release downloads with the documented corrupt file already removed.
        excluded (set[str]): Explicit raw case IDs to omit before loading their image data.

    Returns:
        tuple[list[Case], list[dict[str, str]]]: Scans sorted by raw identifier and recorded explicit exclusions.

    Raises:
        ValueError: Identifiers, modality filenames, source containment, or segmentation availability are invalid.
    """
    aliases = {
        "t2f": "t2f",
        "flair": "t2f",
        "t1c": "t1c",
        "t1ce": "t1c",
        "t1gd": "t1c",
        "t1n": "t1n",
        "t1": "t1n",
        "t2w": "t2w",
        "t2": "t2w",
        "seg": "seg",
    }
    cases: list[Case] = []
    exclusions: list[dict[str, str]] = []
    seen: set[str] = set()
    for role, root, labeled in sources:
        directories: dict[Path, list[Path]] = defaultdict(list)
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz")):
                if not path.resolve(strict=True).is_relative_to(root):
                    raise ValueError(f"Raw NIfTI escapes its source directory: {path}")
                directories[path.parent].append(path)
        if not directories:
            raise ValueError(f"No NIfTI cases in source {role}: {root}")
        for directory, paths in sorted(directories.items()):
            case_id = safe_name(directory.name)
            if case_id in seen:
                raise ValueError(
                    f"Duplicate raw scan identifier across source directories: {case_id}"
                )
            seen.add(case_id)
            if case_id in excluded:
                exclusions.append(
                    {
                        "case_id": case_id,
                        "source_role": role,
                        "reason": "--exclude-case",
                    }
                )
                continue
            files: dict[str, Path] = {}
            token_start = len(case_id) + 1
            for path in paths:
                stem = re.sub(r"\.nii(?:\.gz)?$", "", path.name, flags=re.IGNORECASE)
                modality = aliases.get(stem[token_start:].lower())
                if modality is None or not stem.startswith(
                    (case_id + "-", case_id + "_")
                ):
                    raise ValueError(
                        f"Expected <case-id>-<modality>.nii[.gz], found {path}"
                    )
                if modality in files:
                    raise ValueError(f"Multiple files map to {modality} for {case_id}")
                files[modality] = path
            missing = set(CHANNEL_ORDER) - files.keys()
            if missing:
                raise ValueError(f"Missing modalities for {case_id}: {sorted(missing)}")
            if labeled != ("seg" in files):
                raise ValueError(
                    f"Source {role} expects {'a segmentation' if labeled else 'no segmentation'}: {case_id}"
                )
            match = re.fullmatch(r"(BraTS-GLI-\d+)-(\d{3})", case_id)
            metadata: dict[str, Any] = {}
            if role.startswith(("preoperative", "postoperative")):
                metadata["treatment_status"] = role.partition("_")[0]
            if match:
                phase = "preoperative" if match[2].startswith("0") else "postoperative"
                if metadata.get("treatment_status", phase) != phase:
                    raise ValueError(
                        f"GLI treatment time point conflicts with source role {role}: {case_id}"
                    )
                metadata.update(
                    patient_id=match[1], scan_timepoint=match[2], treatment_status=phase
                )
            cases.append(Case(case_id, case_id, root.name, role, files, metadata))
    unknown = excluded - seen
    if unknown and not allow_missing_exclusions:
        raise ValueError(f"Excluded case IDs were not found: {sorted(unknown)}")
    if not cases:
        raise ValueError("No cases remain after exclusions")
    return sorted(cases, key=lambda case: case.original_name), exclusions


def case_groups(
    cases: Sequence[Case], group_by_patient: bool, dataset: str
) -> list[list[Case]]:
    """
    Join patient, explicit group/site, and known duplicate links into indivisible groups.

    Args:
        cases (Sequence[Case]): Discovered cases with optional patient, site, group, and duplicate metadata.
        group_by_patient (bool): Join all scans of each patient in addition to the explicit group links.
        dataset (str): Release whose known duplicate links apply.

    Returns:
        list[list[Case]]: Groups ordered by their deterministic representative identifier.

    Raises:
        ValueError: Patient grouping is requested for a case without a known patient identifier.
    """
    parent = {case.original_name: case.original_name for case in cases}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def join(first: str, second: str) -> None:
        left, right = find(first), find(second)
        parent[max(left, right)] = min(left, right)

    fields = ("duplicate_component", "group_id", "site_id")
    if group_by_patient:
        fields = ("patient_id", *fields)
    owners: dict[tuple[str, str], str] = {}
    for case in cases:
        patient = case.metadata.get("patient_id")
        if group_by_patient and not patient:
            raise ValueError(
                f"Cannot infer patient for {case.original_name}; supply patient_id in --split-manifest"
            )
        for field_name in fields:
            value = case.metadata.get(field_name)
            if value:
                token = (field_name, str(value))
                if token in owners:
                    join(case.original_name, owners[token])
                else:
                    owners[token] = case.original_name
    if dataset == "BraTS-2025-GLI":
        for first, second in (
            ("BraTS-GLI-02486", "BraTS-GLI-02488"),
            ("BraTS-GLI-02570", "BraTS-GLI-02639"),
            ("BraTS-GLI-02524", "BraTS-GLI-02630"),
            ("BraTS-GLI-02597", "BraTS-GLI-02632"),
        ):
            left = owners.get(("patient_id", first))
            right = owners.get(("patient_id", second))
            if left and right:
                join(left, right)
    elif dataset == "BraTS-2024-GoAT":
        for first, second in (
            ("BraTS-GoAT-00521", "BraTS-GoAT-01289"),
            ("BraTS-GoAT-01639", "BraTS-GoAT-01774"),
            ("BraTS-GoAT-00242", "BraTS-GoAT-02210"),
        ):
            if first in parent and second in parent:
                join(first, second)
    groups: dict[str, list[Case]] = defaultdict(list)
    for case in cases:
        groups[find(case.original_name)].append(case)
    return [groups[key] for key in sorted(groups)]


def read_membership(path: Path, aliases: dict[str, str]) -> list[str]:
    """
    Resolve an explicit membership list while preserving its order.

    Args:
        path (Path): UTF-8 membership file containing one raw or processed identifier per nonempty line.
        aliases (dict[str, str]): Accepted identifiers mapped to their processed names.

    Returns:
        list[str]: Processed identifiers in file order, excluding blank lines.

    Raises:
        ValueError: A case name is unsafe, unknown, or duplicated.
    """
    result = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for name in filter(None, map(str.strip, lines)):
        safe_name(name)
        if name not in aliases:
            raise ValueError(f"Unknown case in {path}: {name}")
        result.append(aliases[name])
    if len(result) != len(set(result)):
        raise ValueError(f"Duplicate case identifiers in {path}")
    return result


def load_nifti(
    path: Path, *, label: bool = False
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Load a finite three-dimensional image in closest-canonical RAS order without resampling.

    Args:
        path (Path): Source NIfTI image.
        label (bool): Read segmentation values as float64 to validate their exact integral encoding.

    Returns:
        tuple[np.ndarray, np.ndarray, dict[str, Any]]: XYZ values, float64 RAS affine, and source/canonical geometry.
            MRI values are float32; segmentation values remain float64 until label validation.

    Raises:
        ValueError: The shape, affine, orientation, or image values are invalid.
    """
    image: Any = nib.load(str(path))
    affine = np.asarray(image.affine, dtype=np.float64)
    if len(image.shape) != 3 or any(size < 1 for size in image.shape):
        raise ValueError(f"Expected a 3-D NIfTI image: {path}, shape={image.shape}")
    if (
        affine.shape != (4, 4)
        or not np.isfinite(affine).all()
        or not np.allclose(affine[3], (0.0, 0.0, 0.0, 1.0), rtol=0.0, atol=1e-12)
        or abs(float(np.linalg.det(affine[:3, :3]))) < 1e-12
    ):
        raise ValueError(f"Invalid NIfTI affine: {path}")
    canonical: Any = nib.as_closest_canonical(image)
    if tuple(nib.aff2axcodes(canonical.affine)) != ("R", "A", "S"):
        raise ValueError(f"Cannot canonicalize image orientation to RAS: {path}")
    array = np.asarray(
        canonical.get_fdata(
            dtype=np.float64 if label else np.float32, caching="unchanged"
        )
    )
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite NIfTI values: {path}")
    return (
        array,
        np.asarray(canonical.affine, dtype=np.float64),
        {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "stored_dtype": str(image.get_data_dtype()),
            "stored_spacing": [float(value) for value in image.header.get_zooms()[:3]],
            "stored_shape": list(image.shape),
            "stored_affine": affine.tolist(),
            "stored_orientation": list(nib.aff2axcodes(image.affine)),
            "canonical_shape": list(canonical.shape),
            "canonical_affine": np.asarray(canonical.affine).tolist(),
            "canonical_orientation": ["R", "A", "S"],
            "canonical_spacing": [
                float(value) for value in canonical.header.get_zooms()[:3]
            ],
        },
    )


def crop_bounds(
    volume: np.ndarray, minimum_size: int
) -> tuple[tuple[slice, ...], list[tuple[int, int]], dict[str, Any]]:
    """
    Preserve mmFormer's maximum-as-exclusive MRI crop and repair deficient axes.

    Args:
        volume (np.ndarray): Canonical raw MRI with XYZC layout and four channels.
        minimum_size (int): Minimum length of each output spatial axis after zero padding.

    Returns:
        tuple[tuple[slice, ...], list[tuple[int, int]], dict[str, Any]]: XYZ crop slices, before/after padding for each axis,
            and geometry recording foreground bounds, original crop bounds, and axis repairs.

    Raises:
        ValueError: The MRI-only crop support is empty.
    """
    support = np.amax(volume, axis=-1) != 0
    coordinates = np.where(support)
    if not coordinates[0].size:
        raise ValueError("MRI foreground is empty")
    crop: list[slice] = []
    padding: list[tuple[int, int]] = []
    foreground, legacy, realized_lengths, corrected_axes = [], [], [], []
    for axis, values in enumerate(coordinates):
        start, stop = int(values.min()), int(values.max())
        foreground.append([start, stop])
        if stop - start < minimum_size:
            extra = (minimum_size - (stop - start)) // 2
            start, stop = start - extra, stop + extra + 1
        if start < 0:
            stop, start = stop - start, 0
        legacy.append([start, stop])
        length = volume.shape[axis]
        stop = min(stop, length)
        realized_lengths.append(stop - start)
        needs_repair = stop - start < minimum_size
        corrected_axes.append(needs_repair)
        remaining = 0
        if needs_repair:
            extent = min(minimum_size, length)
            missing = extent - (stop - start)
            start = min(max(0, start - missing // 2), length - extent)
            stop = start + extent
            remaining = minimum_size - extent
        crop.append(slice(start, stop))
        padding.append((remaining // 2, remaining - remaining // 2))
    return (
        tuple(crop),
        padding,
        {
            "crop_mode": "mmformer",
            "crop_support": "amax(canonical_raw_xyzc, axis=-1) != 0",
            "mri_foreground_bounds_inclusive": foreground,
            "mmformer_legacy_bounds_max_as_exclusive": legacy,
            "mmformer_legacy_realized_shape": realized_lengths,
            "corrected_axes": corrected_axes,
            "crop_bounds": [[bound.start, bound.stop] for bound in crop],
            "padding": padding,
        },
    )


def normalize(
    volume: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """
    Z-score each channel over the full shared nonzero MRI support before cropping.

    Args:
        volume (np.ndarray): Finite canonical XYZC MRI with four channels.

    Returns:
        tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]: Float32 normalized XYZC MRI, boolean XYZ support, and channel
            intensity statistics. Values outside the shared support remain zero; the input is unchanged.

    Raises:
        ValueError: Shared support is empty or a channel has empty or degenerate nonzero intensities.
    """
    brain = np.any(volume != 0, axis=-1)
    normalized = np.zeros_like(volume, dtype=np.float32)
    statistics = []
    for index, token in enumerate(CHANNEL_ORDER):
        channel = volume[..., index]
        own = channel[channel != 0].astype(np.float64)
        own_std = float(own.std()) if own.size else 0.0
        if own_std < 1e-6:
            raise ValueError(
                f"MRI channel {token} is empty or has constant nonzero intensity"
            )
        values = channel[brain].astype(np.float64)
        mean, std = float(values.mean()), float(values.std())
        if std < 1e-6:
            raise ValueError(
                f"MRI channel {token} has degenerate shared-brain variance"
            )
        normalized_values = ((values - mean) / std).astype(np.float32)
        normalized[..., index][brain] = normalized_values
        statistics.append(
            {
                "channel": token,
                "raw_min": float(values.min()),
                "raw_max": float(values.max()),
                "raw_mean": mean,
                "raw_std": std,
                "raw_nonzero_voxels": int(own.size),
                "raw_nonzero_std": own_std,
                "normalized_min": float(normalized_values.min()),
                "normalized_max": float(normalized_values.max()),
                "normalized_mean": float(normalized_values.mean(dtype=np.float64)),
                "normalized_std": float(normalized_values.std(dtype=np.float64)),
            }
        )
    return normalized, brain, statistics


def prepare_case(
    case: Case, minimum_size: int, max_label: int
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, dict[str, Any]]:
    """Normalize, crop and align one scan without writing files.

    Args:
        case (Case): Discovered scan with validated source paths and output name.
        minimum_size (int): Minimum padded size along each spatial axis.
        max_label (int): Maximum allowed raw class, subject to the scan's treatment phase.

    Returns:
        Float32 XYZC MRI, optional int64 XYZ label, cropped support before padding,
        and metadata describing the transform and any discarded label voxels.
    """
    first = CHANNEL_ORDER[0]
    array, reference_affine, metadata = load_nifti(case.files[first])
    shape = array.shape
    arrays = [array]
    source_metadata = {first: metadata}
    for token in CHANNEL_ORDER[1:]:
        array, affine, metadata = load_nifti(case.files[token])
        if array.shape != shape or not np.allclose(
            affine, reference_affine, rtol=1e-5, atol=1e-4
        ):
            raise ValueError(
                f"Canonical geometry mismatch for {case.name}, modality {token}"
            )
        arrays.append(array)
        source_metadata[token] = metadata
    volume = np.stack(arrays, axis=-1)
    del arrays
    crop, padding, geometry = crop_bounds(volume, minimum_size)
    normalized, brain, statistics = normalize(volume)
    del volume
    image = np.ascontiguousarray(
        np.pad(normalized[crop], (*padding, (0, 0))), dtype=np.float32
    )
    del normalized
    segmentation: np.ndarray | None = None
    label_status = "unlabeled"
    support_stats = {}
    label_metadata = None
    dropped: dict[str, int] = {}
    outside_count = 0
    source_label_values: list[int] = []
    source_label_counts: dict[str, int] = {}
    if case.labeled:
        label_status = "labeled"
        raw_label, affine, label_metadata = load_nifti(case.files["seg"], label=True)
        if raw_label.shape != shape or not np.allclose(
            affine, reference_affine, rtol=1e-5, atol=1e-4
        ):
            raise ValueError(
                f"Canonical segmentation geometry mismatch for {case.name}"
            )
        allowed_max = 3 if case.role.startswith("preoperative") else max_label
        values, counts = np.unique(raw_label, return_counts=True)
        if not np.isin(values, range(allowed_max + 1)).all():
            raise ValueError(
                f"Undefined label values for {case.name}: {values.tolist()}; expected integers 0..{allowed_max}"
            )
        label = raw_label.astype(np.int64)
        del raw_label
        source_label_values = [int(value) for value in values]
        source_label_counts = {
            str(int(value)): int(count) for value, count in zip(values, counts)
        }
        outside_count = int(np.count_nonzero((label != 0) & ~brain))
        cropped_label = label[crop]
        dropped = {
            str(value): source_label_counts.get(str(value), 0)
            - int(np.count_nonzero(cropped_label == value))
            for value in range(1, allowed_max + 1)
        }
        segmentation = np.ascontiguousarray(
            np.pad(cropped_label, padding), dtype=np.int64
        )
        nonzero = label.size - source_label_counts.get("0", 0)
        support_stats["outside_shared_mri_foreground_fraction"] = outside_count / max(
            nonzero, 1
        )
    dropped_count = sum(dropped.values())
    offset = np.asarray([bound.start - pad[0] for bound, pad in zip(crop, padding)])
    output_affine = reference_affine.copy()
    output_affine[:3, 3] = reference_affine[:3, :3] @ offset + reference_affine[:3, 3]
    geometry.update(
        canonical_shape=list(shape),
        canonical_affine=reference_affine.tolist(),
        canonical_orientation=["R", "A", "S"],
        output_shape=list(image.shape[:3]),
        output_affine=output_affine.tolist(),
    )
    record = {
        "case_id": case.name,
        "original_name": case.original_name,
        "original_directory": case.source_directory,
        "source_role": case.role,
        "label_status": label_status,
        **case.metadata,
        "source": {
            "modalities": source_metadata,
            "segmentation": label_metadata,
            "source_label_values": source_label_values,
            "source_label_counts": source_label_counts,
        },
        "geometry": geometry,
        "normalization": statistics,
        "label_support": {
            "outside_shared_mri_foreground_voxels": outside_count,
            "dropped_by_crop": dropped,
            "dropped_nonzero_label_voxels": dropped_count,
            **support_stats,
        },
        "output": {},
        "warnings": [],
    }
    if outside_count:
        record["warnings"].append(
            f"Detected {outside_count} positive label voxels outside the shared MRI foreground"
        )
    if dropped_count:
        record["warnings"].append(
            f"The mmFormer crop discarded {dropped_count} positive label voxels"
        )
    return image, segmentation, brain[crop], record


def validate_destination(output: Path, input_roots: Sequence[Path]) -> None:
    """
    Require a new real directory outside raw sources and existing processed datasets.

    Args:
        output (Path): Absolute proposed output directory whose parents must not be symlinks.
        input_roots (Sequence[Path]): Existing raw input roots that the output must neither contain nor reside within.

    Raises:
        ValueError: The output follows a symlink or overlaps a protected raw or processed tree.
        FileExistsError: The destination exists and is nonempty or is not a directory.
    """
    for path in (output, *output.parents):
        if path.is_symlink():
            raise ValueError(f"Refusing a symlink output path or parent: {path}")
        if path.name in {"data_b2nd", "data"} or (path / "vol").is_dir():
            raise ValueError(
                f"Refusing output inside a shared or existing processed data tree: {path}"
            )
    resolved = output.resolve()
    for root in input_roots:
        root = root.resolve(strict=True)
        if resolved.is_relative_to(root) or root.is_relative_to(resolved):
            raise ValueError(f"Output overlaps raw input: {output} and {root}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(
            f"Output must be absent or empty; choose a new --output-dir: {output}"
        )


@contextlib.contextmanager
def staging_directory(output: Path, input_roots: Sequence[Path]) -> Iterator[Path]:
    """Lock a validated destination and publish a complete conversion in one rename.

    A failed conversion discards only its private directory. Check the destination
    again under the lock and after conversion, since data preparation can take hours.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.lock")
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"Another preprocessing run is writing {output}"
            ) from error
        validate_destination(output, input_roots)
        with tempfile.TemporaryDirectory(
            prefix=f".{output.name}.incomplete-", dir=output.parent
        ) as temporary:
            staging = Path(temporary)
            yield staging
            validate_destination(output, input_roots)
            staging.rename(output)
