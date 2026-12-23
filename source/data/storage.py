from __future__ import annotations

import collections
import dataclasses
import json
import math
import os
import pathlib
import typing
from collections import abc

import blosc2
import numpy as np

from source.data import schema


class CaseArrays(typing.NamedTuple):
    """Read-only arrays for the parts of a case used by the current stage."""

    volume: blosc2.NDArray
    label: blosc2.NDArray | None
    foreground: np.ndarray | None


@dataclasses.dataclass(frozen=True)
class CaseStorageSpec:
    """Paths for one XYZC volume, aligned XYZ label, and exact foreground index."""

    name: str
    volume_path: pathlib.Path
    label_path: pathlib.Path | None
    foreground_path: pathlib.Path | None
    verified_all_background: bool = False

    def open(self) -> CaseArrays:
        """Open only the image, label and sampling paths requested by this dataset."""
        return CaseArrays(
            open_array(self.volume_path),
            open_array(self.label_path) if self.label_path is not None else None,
            np.load(self.foreground_path, mmap_mode="r", allow_pickle=False)
            if self.foreground_path is not None
            else None,
        )


def open_array(path: str | pathlib.Path) -> blosc2.NDArray:
    """Map a B2ND array read-only without decoding voxel data."""
    # Blosc2 4.1.2 accepts a string mmap_mode despite its dict-only keyword annotations.
    open_b2nd = typing.cast(abc.Callable[..., object], blosc2.open)
    array = open_b2nd(str(path), mode="r", mmap_mode="r", dparams={"nthreads": 1})
    if not isinstance(array, blosc2.NDArray):
        raise ValueError(f"Expected a B2ND array at {path}")
    return array


class CaseArrayCache:
    """Retain a bounded number of open cases per process and reopen them in workers."""

    def __init__(self, max_cached_handles: int = 32) -> None:
        self.max_cached_handles = max(1, int(max_cached_handles))
        self._pid: int | None = None
        self._handles: collections.OrderedDict[CaseStorageSpec, CaseArrays] = (
            collections.OrderedDict()
        )

    def get(self, spec: CaseStorageSpec) -> CaseArrays:
        """Reopen inherited handles after fork and evict the least recently used case."""
        pid = os.getpid()
        if self._pid != pid:
            self.close()
            self._pid = pid
        arrays = self._handles.pop(spec, None)
        if arrays is None:
            arrays = spec.open()
        self._handles[spec] = arrays
        if len(self._handles) > self.max_cached_handles:
            self._handles.popitem(last=False)
        return arrays

    def close(self) -> None:
        """Drop the mappings held by this process. Blosc2 releases them with their final reference."""
        self._handles.clear()
        self._pid = None

    def __reduce__(self) -> tuple[type[CaseArrayCache], tuple[int]]:
        """Serialize the handle budget without copying mapped data into worker processes."""
        return type(self), (self.max_cached_handles,)


def validate_foreground_indices(indices: np.ndarray, voxel_count: int) -> None:
    """Validate archive uint32 or current integer sidecars in bounded blocks without decoding labels."""

    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Foreground sidecar must be a one-dimensional integer array")
    previous = -1
    for start in range(0, indices.size, 1_000_000):
        stop = start + 1_000_000
        block = indices[start:stop]
        if (
            int(block[0]) <= previous
            or int(block[-1]) >= voxel_count
            or np.any(block[1:] <= block[:-1])
        ):
            raise ValueError(
                "Foreground indices must be strictly ordered and increasing and within the label shape"
            )
        previous = int(block[-1])


def xyzc_to_cxyz(volume: np.ndarray) -> np.ndarray:
    """
    Convert the on-disk XYZC contract to the model's CXYZ contract.

    Args:
        volume (np.ndarray): CPU floating array shaped ``[X, Y, Z, 4]`` in ``(FLAIR, T1ce, T1, T2)`` channel order.

    Returns:
        np.ndarray: Contiguous CPU float32 array shaped ``[4, X, Y, Z]`` with the same modality order.
    """

    array = validate_xyzc(volume)
    try:
        with np.errstate(over="raise"):
            return np.array(
                np.moveaxis(array, -1, 0), dtype=np.float32, order="C", copy=True
            )
    except FloatingPointError as exc:
        raise ValueError(
            "Volume contains infinite values after float32 conversion"
        ) from exc


def validate_xyzc(volume: np.ndarray) -> np.ndarray:
    """Validate a stored crop without changing its layout or copying the volume."""
    array = np.asarray(volume)
    if array.ndim != 4 or array.shape[-1] != schema.NUM_MODALITIES:
        raise ValueError(
            f"Expected a 4D XYZC volume with modalities {schema.MODALITY_ORDER}, got shape {array.shape}"
        )
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError(f"Expected a floating-point volume, got dtype {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError("Volume contains NaN or infinite values")
    return array


def _verified_met_background(root: pathlib.Path) -> dict[str, tuple[int, ...]]:
    """Read declared empty MET masks for shape and sidecar validation before sampling."""
    path = root / "manifest.json"
    known = schema.find_dataset_spec(root.name)
    if known is not None and known.name != "BraTS-2025-MET":
        return {}
    if not path.is_file():
        return {}
    manifest = json.loads(path.read_bytes())
    dataset = manifest.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("key") != "brats2025_met":
        return {}

    confirmed = {}
    seen = set()
    for case in manifest.get("cases", []):
        name = case["case_id"]
        if name in seen:
            raise ValueError(f"Duplicate MET case in {path}: {name}")
        seen.add(name)
        output = case.get("output")
        if (
            case.get("label_status") != "labeled"
            or not isinstance(output, dict)
            or output.get("verified_all_background") is not True
        ):
            continue
        shape = output.get("label_shape")
        geometry = case.get("geometry")
        if (
            not isinstance(shape, list)
            or len(shape) != 3
            or any(type(n) is not int or n <= 0 for n in shape)
            or not isinstance(geometry, dict)
            or geometry.get("output_shape") != shape
        ):
            raise ValueError(f"Conflicting MET label and output shapes for {name}")
        confirmed[name] = tuple(shape)
    return confirmed


def validate_processed_cases(
    root: str | pathlib.Path,
    names: abc.Sequence[str],
    *,
    require_labels: bool,
    minimum_spatial_size: int | abc.Sequence[int] | None = None,
    require_foreground: bool = True,
    strict_b2nd_dtype: bool = True,
) -> list[CaseStorageSpec]:
    """
    Validate pairing and headers. Decode empty-index labels once to catch missing foreground before sampling.

    Args:
        root (str | pathlib.Path): Processed dataset root containing ``vol`` and optionally ``seg`` folders.
        names (abc.Sequence[str]): Nonempty canonical case identifiers.
        require_labels (bool): Whether every case must have a segmentation.
        minimum_spatial_size (int | abc.Sequence[int] | None): Optional scalar or three-axis minimum extent in ``(X, Y, Z)``
            order.
        require_foreground (bool): Whether labeled B2ND cases require the exact positive/background sampling sidecar.
        strict_b2nd_dtype (bool): Require float32 B2ND training volumes; native evaluation also accepts other floating dtypes.

    Returns:
        list[CaseStorageSpec]: Validated storage paths in the requested case order, without retained open handles.
    """

    if not names:
        raise ValueError("A dataset split must contain at least one case")

    root = pathlib.Path(root)
    minimum = (1, 1, 1)
    if minimum_spatial_size is not None:
        minimum = (
            (minimum_spatial_size,) * 3
            if isinstance(minimum_spatial_size, int)
            else tuple(minimum_spatial_size)
        )
        if len(minimum) != 3 or any(size <= 0 for size in minimum):
            raise ValueError(
                f"minimum_spatial_size must contain three positive values, got {minimum}"
            )

    verified = (
        _verified_met_background(root) if require_labels and require_foreground else {}
    )
    specs = []
    errors = []
    for name in names:
        if len(errors) >= 10:
            break
        if not name or pathlib.Path(name).name != name or name in {".", ".."}:
            errors.append(f"Invalid case identifier: {name!r}")
            continue

        volume_path = root / "vol" / f"{name}_vol.b2nd"
        label_file = root / "seg" / f"{name}_seg.b2nd"
        if not volume_path.is_file():
            errors.append(f"Missing B2ND volume for {name}: {volume_path}")
            continue
        if require_labels and not label_file.is_file():
            errors.append(f"Missing label for {name}: expected B2ND at {label_file}")
            continue

        index_path = None
        if require_foreground:
            sidecar = root / "sampling" / f"{name}_foreground.npy"
            if sidecar.is_file():
                index_path = sidecar
            elif require_labels or label_file.is_file():
                errors.append(
                    f"B2ND label requires an exact foreground sidecar: {sidecar}"
                )
                continue
        spec = CaseStorageSpec(
            name,
            volume_path,
            label_file if require_labels else None,
            index_path,
            name in verified,
        )
        arrays = None
        try:
            arrays = spec.open()
            if (
                arrays.volume.ndim != 4
                or arrays.volume.shape[-1] != schema.NUM_MODALITIES
            ):
                errors.append(
                    f"invalid XYZC volume shape {arrays.volume.shape} for {name}"
                )
                continue
            if strict_b2nd_dtype and arrays.volume.dtype != np.float32:
                errors.append(f"B2ND volume must be float32 for {name}")
                continue
            if not np.issubdtype(arrays.volume.dtype, np.floating):
                errors.append(f"invalid volume dtype {arrays.volume.dtype} for {name}")
                continue
            shape = tuple(arrays.volume.shape[:3])
            if any(actual < needed for actual, needed in zip(shape, minimum)):
                errors.append(
                    f"crop size {minimum} exceeds spatial shape {shape} for {name}"
                )
                continue
            if arrays.label is not None:
                if not np.issubdtype(arrays.label.dtype, np.integer):
                    errors.append(
                        f"invalid label dtype {arrays.label.dtype} for {name}"
                    )
                    continue
                if tuple(arrays.label.shape) != shape:
                    errors.append(
                        f"volume/label shape mismatch for {name}: {shape} vs {arrays.label.shape}"
                    )
                    continue
            if arrays.foreground is not None:
                validate_foreground_indices(arrays.foreground, math.prod(shape))
            if spec.verified_all_background and (
                shape != verified[name]
                or (arrays.foreground is not None and arrays.foreground.size)
            ):
                errors.append(
                    f"Verified background metadata disagrees with shape or foreground index for {name}"
                )
                continue
            # Decode an entire label only when its index declares an empty annotation.
            if (
                arrays.label is not None
                and arrays.foreground is not None
                and not arrays.foreground.size
                and np.any(arrays.label[:])
            ):
                errors.append(
                    f"Expected an empty segmentation but found foreground voxels for {name}"
                )
                continue
            specs.append(spec)
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append(f"could not read {name}: {exc}")
        finally:
            del arrays

    if errors:
        raise ValueError("Invalid processed dataset:\n- " + "\n- ".join(errors))
    return specs
