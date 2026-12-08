"""Strict paired-image manifests and reproducible SR sampling.

No image resize or color-mode conversion is implicit. Manifest identities use
content hashes, not machine-specific root paths. Sampling consumes only the
provided CPU torch.Generator, so checkpointing it restores the next crop.
"""
from dataclasses import dataclass
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch


_REQUIRED = ("image_id", "dataset_id", "split", "scale", "lr_path", "hr_path")
_COLUMNS = _REQUIRED + ("lr_sha256", "hr_sha256", "hr_pixel_sha256",
                       "lr_height", "lr_width", "hr_height", "hr_width")
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_SPLITS = {"train": "train", "val": "val", "valid": "val",
           "validation": "val", "test": "test"}


def _split(value):
    try:
        return _SPLITS[str(value).strip().lower()]
    except KeyError:
        raise ValueError(f"unsupported split {value!r}; expected train/val/test")


def _positive_integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = int(value)
    except (ValueError, TypeError):
        raise ValueError(f"{name} must be a positive integer")
    if result < 1 or str(result) != str(value).strip():
        raise ValueError(f"{name} must be a positive integer")
    return result


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rgb(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"image is missing or not a regular file: {path}")
    try:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"multi-frame image is unsupported: {path}")
            if image.mode != "RGB":
                raise ValueError(f"expected explicit 8-bit RGB image, got {image.mode}: {path}")
            array = np.array(image)
    except (OSError, SyntaxError) as error:
        raise ValueError(f"cannot decode image {path}: {error}") from error
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected uint8 HWC RGB data: {path}")
    if min(array.shape[:2]) < 1:
        raise ValueError(f"empty image: {path}")
    return array


def _pixel_sha(array):
    digest = hashlib.sha256(str(tuple(array.shape)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _pair_shape(lr, hr, scale):
    if hr.shape[0] != lr.shape[0] * scale or hr.shape[1] != lr.shape[1] * scale:
        raise ValueError(f"LR/HR dimensions do not align at x{scale}: "
                         f"LR={lr.shape[:2]}, HR={hr.shape[:2]}; no implicit crop/resize")


def _signature(path):
    value = Path(path).stat()
    return (value.st_size, value.st_mtime_ns)


def _resolve_path(value, base):
    value = Path(str(value)).expanduser()
    return str((value if value.is_absolute() else base / value).resolve())


def _validate_record(record, base, verify_hashes):
    if any(record.get(key) in (None, "") for key in _REQUIRED):
        raise ValueError(f"each pair must have fields {_REQUIRED}")
    result = dict(record)
    result["image_id"] = str(record["image_id"]).strip()
    result["dataset_id"] = str(record["dataset_id"]).strip()
    if not result["image_id"] or not result["dataset_id"]:
        raise ValueError("image_id and dataset_id must be nonempty")
    result["split"] = _split(record["split"])
    result["scale"] = _positive_integer(record["scale"], "scale")
    for role in ("lr", "hr"):
        result[f"{role}_path"] = _resolve_path(record[f"{role}_path"], base)
    lr, hr = _read_rgb(result["lr_path"]), _read_rgb(result["hr_path"])
    _pair_shape(lr, hr, result["scale"])
    for role, pixels in (("lr", lr), ("hr", hr)):
        actual = _file_sha(result[f"{role}_path"])
        expected = str(record.get(f"{role}_sha256") or "").lower()
        if verify_hashes and expected and actual != expected:
            raise ValueError(f"{role.upper()} file hash mismatch for {result['image_id']}")
        result[f"{role}_sha256"] = actual
        result[f"{role}_height"], result[f"{role}_width"] = pixels.shape[:2]
        result[f"_{role}_signature"] = _signature(result[f"{role}_path"])
    actual_pixel_hash = _pixel_sha(hr)
    expected = str(record.get("hr_pixel_sha256") or "").lower()
    if verify_hashes and expected and actual_pixel_hash != expected:
        raise ValueError(f"HR pixel hash mismatch for {result['image_id']}")
    result["hr_pixel_sha256"] = actual_pixel_hash
    return result


@dataclass
class PairManifest:
    records: list
    sha256: str

    def select(self, split, dataset=None):
        """Return records in canonical order; missing selections are explicit."""
        wanted = _split(split)
        rows = [dict(row) for row in self.records
                if row["split"] == wanted and (dataset is None or row["dataset_id"] == dataset)]
        if not rows:
            raise ValueError(f"manifest contains no {wanted} pairs for dataset={dataset!r}")
        return rows


def load_manifest(path, data_root=None, verify_hashes=True):
    """Validate CSV pairs and detect exact decoded-HR cross-split leakage.

    Hashes are always measured. verify_hashes=False only skips comparing them to
    optional declared hashes; it does not weaken manifest identity or leakage
    checking. Exact pixel hashes do not detect resized/edited near-duplicates.
    """
    path = Path(path).expanduser().resolve()
    base = Path(data_root).expanduser().resolve() if data_root is not None else path.parent
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(_REQUIRED).issubset(reader.fieldnames):
            raise ValueError(f"manifest must have CSV columns {_REQUIRED}")
        rows = [_validate_record(record, base, verify_hashes) for record in reader]
    if not rows:
        raise ValueError("manifest contains no image pairs")
    rows.sort(key=lambda row: (row["dataset_id"], row["split"], row["scale"], row["image_id"]))
    keys, known_images, known_content = set(), {}, {}
    for row in rows:
        key = (row["dataset_id"], row["split"], row["scale"], row["image_id"])
        if key in keys:
            raise ValueError(f"duplicate pair identity: {key}")
        keys.add(key)
        # Same dataset image cannot occur in another split, even if re-encoded
        # or modified; content check additionally catches renamed copies.
        identity = (row["dataset_id"], row["image_id"])
        prior = known_images.setdefault(identity, row["split"])
        if prior != row["split"]:
            raise ValueError(f"cross-split image identity leakage: {identity}")
        prior = known_content.setdefault(row["hr_pixel_sha256"], row["split"])
        if prior != row["split"]:
            raise ValueError(f"cross-split HR content leakage: {row['image_id']}")
    identity_keys = ("dataset_id", "split", "image_id", "scale", "lr_sha256", "hr_sha256",
                     "hr_pixel_sha256", "lr_height", "lr_width", "hr_height", "hr_width")
    identity = [{key: row[key] for key in identity_keys} for row in rows]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return PairManifest(rows, digest)


def load_pair(record):
    """Read a pair without interpolation, rejecting changes to validated files."""
    scale = _positive_integer(record["scale"], "scale")
    arrays = []
    for role in ("lr", "hr"):
        path = record[f"{role}_path"]
        # Fast unchanged-file path. If metadata changed, rehash before accepting.
        if f"_{role}_signature" in record and _signature(path) != tuple(record[f"_{role}_signature"]):
            if _file_sha(path) != record[f"{role}_sha256"]:
                raise ValueError(f"{role.upper()} image changed after manifest validation: {path}")
        array = _read_rgb(path)
        if f"{role}_height" in record and array.shape[:2] != (int(record[f"{role}_height"]), int(record[f"{role}_width"])):
            raise ValueError(f"{role.upper()} dimensions changed after manifest validation: {path}")
        arrays.append(array)
    _pair_shape(arrays[0], arrays[1], scale)
    return tuple(torch.from_numpy(array.copy()).permute(2, 0, 1).contiguous().float().div_(255)
                 for array in arrays)


def _sampling_inputs(records, patch_size, scale):
    patch_size = _positive_integer(patch_size, "patch_size")
    scale = _positive_integer(scale, "scale")
    if not records:
        raise ValueError("cannot sample an empty record collection")
    for row in records:
        if _positive_integer(row["scale"], "scale") != scale:
            raise ValueError("sampling records must all use the requested scale")
        if _split(row["split"]) != "train":
            raise ValueError("training crops/center references require train-only records")
        if "lr_height" in row and min(int(row["lr_height"]), int(row["lr_width"])) < patch_size:
            raise ValueError(f"image {row['image_id']} is smaller than requested LR patch {patch_size}")
    return patch_size, scale


def _crop_metadata(record, top, left, patch, hflip=False, rot90=0):
    scale = int(record["scale"])
    return dict(image_id=record["image_id"], dataset_id=record["dataset_id"], split="train",
                scale=scale, lr_top=top, lr_left=left, patch_size=patch,
                hr_top=top * scale, hr_left=left * scale, hr_patch_size=patch * scale,
                hflip=hflip, rot90=rot90, lr_sha256=record.get("lr_sha256"),
                hr_sha256=record.get("hr_sha256"))


def sample_batch(records, batch_size, patch_size, scale, generator, augment=True):
    """Uniform image sampling with replacement, then paired crop/dihedral transform.

    Draws for each sample are kept together, so partitioning an effective batch
    into different microbatches produces the same sample sequence.
    """
    patch, scale = _sampling_inputs(records, patch_size, scale)
    batch_size = _positive_integer(batch_size, "batch_size")
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("sampling needs an explicit CPU torch.Generator")
    if not isinstance(augment, bool):
        raise ValueError("augment must be a boolean")
    lr_batch, hr_batch, metadata = [], [], []
    for _ in range(batch_size):
        index = int(torch.randint(len(records), (1,), generator=generator))
        row = records[index]
        lr, hr = load_pair(row)
        height, width = lr.shape[-2:]
        if min(height, width) < patch:
            raise ValueError(f"image {row['image_id']} is smaller than requested LR patch {patch}")
        top = int(torch.randint(height - patch + 1, (1,), generator=generator))
        left = int(torch.randint(width - patch + 1, (1,), generator=generator))
        low = lr[:, top:top + patch, left:left + patch]
        high = hr[:, top * scale:(top + patch) * scale, left * scale:(left + patch) * scale]
        flip = bool(int(torch.randint(2, (1,), generator=generator))) if augment else False
        rotation = int(torch.randint(4, (1,), generator=generator)) if augment else 0
        if flip:
            low, high = low.flip(-1), high.flip(-1)
        if rotation:
            low, high = torch.rot90(low, rotation, (-2, -1)), torch.rot90(high, rotation, (-2, -1))
        lr_batch.append(low)
        hr_batch.append(high)
        metadata.append(_crop_metadata(row, top, left, patch, flip, rotation))
    return torch.stack(lr_batch), torch.stack(hr_batch), metadata


def center_reference_manifest(records, count, patch_size, scale):
    """Describe the deterministic, unaugmented training-only bootstrap crops."""
    patch, scale = _sampling_inputs(records, patch_size, scale)
    count = _positive_integer(count, "count")
    selected = sorted(records, key=lambda row: (row["image_id"], row["dataset_id"]))[:count]
    result = []
    for row in selected:
        if "lr_height" in row:
            height, width = int(row["lr_height"]), int(row["lr_width"])
        else:
            low, _ = load_pair(row)
            height, width = low.shape[-2:]
        if min(height, width) < patch:
            raise ValueError(f"center image {row['image_id']} is smaller than patch {patch}")
        meta = _crop_metadata(row, (height - patch) // 2, (width - patch) // 2, patch)
        meta["sample_id"] = (f"{row['dataset_id']}/{row['image_id']}/x{scale}/"
                             f"center:{meta['lr_top']},{meta['lr_left']},{patch}")
        result.append(meta)
    return result


def center_references(records, count, patch_size, scale):
    manifest = center_reference_manifest(records, count, patch_size, scale)
    by_id = {(row["dataset_id"], row["image_id"]): row for row in records}
    refs = []
    for meta in manifest:
        low, _ = load_pair(by_id[(meta["dataset_id"], meta["image_id"])])
        y, x, patch = meta["lr_top"], meta["lr_left"], meta["patch_size"]
        refs.append((meta["sample_id"], low[:, y:y+patch, x:x+patch].unsqueeze(0).contiguous()))
    return refs


def _image_index(directory):
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f"image directory does not exist: {directory}")
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS:
            if path.stem in result:
                raise ValueError(f"duplicate image stem {path.stem!r} under {directory}")
            result[path.stem] = path
    if not result:
        raise ValueError(f"no supported images under {directory}")
    return result


def discover_pairs(hr_dir, lr_dir, dataset_id, split, scale, lr_suffix="", root=None):
    """Discover strict stem-matched pairs, e.g. 0001.png / 0001x4.png.

    Scanning is recursive but duplicate stems are rejected. root controls CSV
    path presentation only; paths outside a supplied root are rejected.
    """
    scale, split = _positive_integer(scale, "scale"), _split(split)
    high, low = _image_index(hr_dir), _image_index(lr_dir)
    expected = {stem + lr_suffix for stem in high}
    if set(low) != expected:
        raise ValueError(f"paired file mismatch: missing LR={sorted(expected-set(low))[:10]}, "
                         f"extra LR={sorted(set(low)-expected)[:10]}")
    base = Path(root).expanduser().resolve() if root is not None else None
    result = []
    for stem, hr in high.items():
        lr = low[stem + lr_suffix]
        row = _validate_record(dict(image_id=stem, dataset_id=dataset_id, split=split,
                                    scale=scale, lr_path=str(lr), hr_path=str(hr)), Path.cwd(), True)
        if base is not None:
            try:
                row["lr_path"] = str(lr.relative_to(base))
                row["hr_path"] = str(hr.relative_to(base))
            except ValueError:
                raise ValueError("discovered image is outside requested root")
        result.append({key: row[key] for key in _COLUMNS})
    return result


def write_manifest(records, path):
    """Write a portable CSV. load_manifest performs cross-record validation."""
    if not records:
        raise ValueError("refusing to write an empty manifest")
    for row in records:
        if any(row.get(key) in (None, "") for key in _REQUIRED):
            raise ValueError(f"missing required manifest value: {row}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=_COLUMNS, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow(row)
