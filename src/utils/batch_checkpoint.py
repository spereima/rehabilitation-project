"""Resumable batch order and atomic checkpoints for the angle training CLIs."""

import hashlib
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler


def save_checkpoint(state, path):
    # A fixed temporary name keeps storage bounded even after a process is killed.
    # Like the training outputs themselves, each run directory has one writer.
    temporary = str(path) + ".tmp"
    try:
        with open(temporary, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def rng_state(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        "torch_mps": torch.mps.get_rng_state() if device.type == "mps" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    elif device.type == "mps":
        torch.mps.set_rng_state(state["torch_mps"])


def fingerprint(config, train_csv, norm_path, val_csv=None):
    paths = {"train_manifest": train_csv, "normalization": norm_path}
    if val_csv is not None:
        paths["validation_manifest"] = val_csv
    result = {}
    for key, path in paths.items():
        with open(path, "rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            result[key] = digest.hexdigest()
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    result["configuration"] = hashlib.sha256(encoded).hexdigest()
    return result


class OffsetSampler(Sampler):
    def __init__(self, order, offset):
        self.order = order
        self.offset = offset

    def __iter__(self):
        return (int(self.order[i]) for i in range(self.offset, len(self.order)))

    def __len__(self):
        return len(self.order) - self.offset


def epoch_loader(dataset, batch_size, num_workers, resume=None):
    """Use the existing shuffle=True seeding order, but track completed work ourselves.

    The current RGB and SILS transforms (nearest resize + ToTensor) are
    deterministic. Worker RNG streams are not relied upon: resuming may assign
    a given sample to a different worker. A stochastic transform would need
    deterministic per-sample seeding before it could use this loader.
    """
    if resume is None:
        # DataLoader consumes its base seed before RandomSampler draws its seed.
        torch.empty((), dtype=torch.int64).random_()
        seed = torch.empty((), dtype=torch.int64).random_().item()
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))
        completed = 0
    else:
        order = resume["order"]
        completed = resume["completed_batches"]

    sampler = OffsetSampler(order, min(completed * batch_size, len(dataset)))
    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
        pin_memory=True, drop_last=False, generator=torch.Generator().manual_seed(0),
    ), order, completed


def load_candidate(path, expected_kind, allow_legacy):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or not {
            "epoch", "model_state_dict", "optimizer_state_dict", "scaler_state_dict"
        }.issubset(ckpt):
            raise ValueError("missing training state")
        epoch = ckpt["epoch"]
        if type(epoch) is not int or epoch < 1:
            raise ValueError("invalid epoch")
        if "checkpoint_kind" not in ckpt:
            return ckpt if allow_legacy else None
        if ckpt["checkpoint_kind"] != expected_kind:
            raise ValueError("unexpected checkpoint kind")
        if not {"fingerprint", "rng", "best_val_mae", "epochs_without_improvement"} <= ckpt.keys():
            raise ValueError("missing resume state")
        if expected_kind == "batch":
            count, order = ckpt["completed_batches"], ckpt["order"]
            if not (type(count) is int and count >= 1):
                raise ValueError("invalid completed-batch count")
            if not (isinstance(order, torch.Tensor) and order.dtype == torch.long
                    and order.ndim == 1
                    and torch.equal(order.sort().values, torch.arange(len(order)))):
                raise ValueError("invalid sampler order")
            if set(ckpt["running"]) != {"loss", "mae", "rmse"}:
                raise ValueError("invalid training metrics")
        return ckpt
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError,
            KeyError, TypeError, IndexError, AttributeError) as exc:
        print(f"[resume] Ignoring unreadable checkpoint {path}: {exc}")
        return None


def validate_batch(ckpt, n_samples, n_batches):
    if ckpt["completed_batches"] > n_batches or len(ckpt["order"]) != n_samples:
        raise ValueError("Batch checkpoint does not match the current DataLoader")


def select_checkpoint(directory, max_epochs, *,
                      legacy_archives=False):
    """Compare saved progress, never mtime. A committed epoch beats its batch."""
    directory = Path(directory)
    last_path = directory / "last.pth"
    selected_path = last_path
    best = (load_candidate(last_path, "epoch", True)
            if last_path.is_file() else None)
    if best is not None and best["epoch"] > max_epochs:
        raise RuntimeError("The latest checkpoint is beyond training.epochs.")
    for epoch in range(max_epochs, best["epoch"] if best else 0, -1):
        path = directory / f"epoch_{epoch}.pth"
        if path.is_file():
            archive = load_candidate(path, "epoch", legacy_archives)
            if archive is not None and archive["epoch"] == epoch:
                best = archive
                selected_path = path
                break
    path = directory / "batch_last.pth"
    if path.is_file():
        partial = load_candidate(path, "batch", False)
        if partial is not None and partial["epoch"] > max_epochs:
            raise RuntimeError("The batch checkpoint is beyond training.epochs.")
        if partial is not None and (best is None or partial["epoch"] > best["epoch"]):
            return partial, path
    if best is None and (last_path.is_file() or path.is_file()):
        raise RuntimeError("No readable checkpoint found; refusing to restart this run silently.")
    return best, selected_path if best is not None else None


def check_fingerprint(ckpt, current):
    if "fingerprint" in ckpt and ckpt["fingerprint"] != current:
        changed = sorted(key for key in ckpt["fingerprint"].keys() | current.keys()
                         if ckpt["fingerprint"].get(key) != current.get(key))
        raise RuntimeError(f"Checkpoint is incompatible (changed: {', '.join(changed)}). "
                           "Restore the original inputs or use a new run directory.")


def clear_batch(path):
    Path(path).unlink(missing_ok=True)
