"""Small CPU integration tests; no UCOPhyRehab data or pretrained weights."""
import json
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader, Dataset, default_collate

from src.cli import build_manifest, train_cv, train_final
from src.utils import batch_checkpoint
from src.utils.batch_checkpoint import epoch_loader, save_checkpoint, select_checkpoint


def pickle_collate(items):
    # Optional transport for test runners that prohibit Unix-domain sockets.
    return tuple(tensor.numpy() for tensor in default_collate(items))


class PickleDataLoader(DataLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, collate_fn=pickle_collate)

    def __iter__(self):
        for batch in super().__iter__():
            yield tuple(torch.from_numpy(value) for value in batch)


@pytest.fixture(autouse=True)
def worker_transport(monkeypatch):
    if os.getenv("REHAB_TEST_PICKLE_BATCHES") == "1":
        for module in (train_cv, train_final, batch_checkpoint):
            monkeypatch.setattr(module, "DataLoader", PickleDataLoader)


class Frames(Dataset):
    def __init__(self, cfg=None, active_split="train"):
        self.n = 69 if active_split == "train" else 17

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.tensor([float(i)]), torch.tensor(i / 40), i


class Regressor(nn.Module):
    seen = []

    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 6), nn.Dropout(0.25), nn.Linear(6, 1))

    def forward(self, x):
        if self.training:
            self.seen.extend(int(i) for i in x.flatten())
            x = x + (random.random() + np.random.rand())
        return self.net(x / 100).squeeze(-1)


def setup_trainer(monkeypatch, module, tmp_path, *, name="run", interval=2):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "RGBFolderDataset", Frames)
    monkeypatch.setattr(module, "get_model", lambda cfg: Regressor)
    monkeypatch.setattr(module, "get_loss", lambda cfg: nn.MSELoss())
    cfg = OmegaConf.create({
        "project": {"name": "p", "run_name": name},
        "data": {"modality": "rgb", "split_name": "s", "dataset_loader": "RGBFolderDataset"},
        "model": {}, "loss": {},
        "logging": {"print_every": 1, "tensorboard_log": False},
        "training": {"epochs": 2, "seed": 42, "batch_size": 16, "num_workers": 4,
                     "device": "cpu", "amp": False, "grad_clip": 1.0, "lr": 0.001,
                     "weight_decay": 0.05, "checkpoint_save_every": 1,
                     "checkpoint_save_every_batches": interval},
        "validation": {"enabled": True, "every_n_epochs": 1},
    })
    manifests = Path("data/manifests/p/rgb/s") / name
    manifests.mkdir(parents=True, exist_ok=True)
    (manifests / "s_train.csv").write_text("idx\n" + "\n".join(map(str, range(69))))
    (manifests / "s_val.csv").write_text("idx\n0\n")
    (manifests / "s_norm_params.json").write_text(json.dumps({"std": 3, "mean": 1}))
    return cfg, Path("output/p/rgb/s") / name, manifests


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def assert_exact(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_exact(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_exact(x, y)
    else:
        assert a == b


class Interrupted(Exception):
    pass


@pytest.mark.parametrize("trainer", [train_cv, train_final])
@pytest.mark.parametrize("interrupt_at", [2, 5])
def test_interrupted_training(monkeypatch, tmp_path, trainer, interrupt_at):
    cfg, straight, _ = setup_trainer(monkeypatch, trainer, tmp_path, name="straight")
    Regressor.seen = []
    trainer.main.__wrapped__(cfg)
    straight_order = Regressor.seen.copy()
    cfg, resumed, _ = setup_trainer(monkeypatch, trainer, tmp_path, name="resumed")
    Regressor.seen = []

    def interrupt(state, path):
        if state.get("completed_batches") == interrupt_at:
            save_checkpoint(state, path)
            raise Interrupted
        save_checkpoint(state, path)

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "save_checkpoint", interrupt)
        with pytest.raises(Interrupted):
            trainer.main.__wrapped__(cfg)

    log = resumed / "logs/train_log.txt"
    checkpoint_dir = resumed / "checkpoints"
    assert "FINISHED" not in log.read_text()
    assert "[validation]" not in log.read_text()
    assert len(Regressor.seen) == min(interrupt_at * 16, 69)
    assert load(checkpoint_dir / "batch_last.pth")["completed_batches"] == interrupt_at

    trainer.main.__wrapped__(cfg)
    assert Regressor.seen == straight_order
    assert f"after batch {interrupt_at}/5" in log.read_text()
    assert not (checkpoint_dir / "batch_last.pth").exists()
    assert "[validation] Epoch 1" in log.read_text()
    assert "saved checkpoint" in log.read_text()
    assert "FINISHED" in log.read_text()
    for name in ("epoch_1.pth", "epoch_2.pth", "last.pth", "best.pth"):
        a, b = [load(root / "checkpoints" / name) for root in (straight, resumed)]
        a.pop("fingerprint", None)
        b.pop("fingerprint", None)
        assert_exact(a, b)
    metric_lines = lambda path: [line for line in path.read_text().splitlines()
                                 if line.startswith(("[train]", "[validation]"))]
    assert metric_lines(straight / "logs/train_log.txt") == metric_lines(log)


@pytest.mark.parametrize("trainer", [train_cv, train_final])
def test_migrate_legacy_epoch(monkeypatch, tmp_path, trainer):
    cfg, run, _ = setup_trainer(monkeypatch, trainer, tmp_path, name="legacy")
    ckpt_dir = run / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    model = Regressor(None)
    legacy = {"epoch": 1, "model_state_dict": model.state_dict(),
              "optimizer_state_dict": torch.optim.AdamW(model.parameters()).state_dict(),
              "scaler_state_dict": {}}
    if trainer is train_cv:
        legacy.update(best_val_mae=0.0, epochs_without_improvement=2)
    save_checkpoint(legacy, ckpt_dir / ("last.pth" if trainer is train_cv else "epoch_1.pth"))
    Regressor.seen = []
    trainer.main.__wrapped__(cfg)
    assert len(Regressor.seen) == 69
    assert not (ckpt_dir / "batch_last.pth").exists()
    log = (run / "logs/train_log.txt").read_text()
    assert "[resume] From epoch 2" in log
    assert "[validation] Epoch 1" not in log
    assert "FINISHED" in log
    if trainer is train_cv:
        assert load(ckpt_dir / "last.pth")["epochs_without_improvement"] == 3
        assert "[early stopping] Stopped at epoch 2." in log


def test_shuffle_compatibility():
    torch.manual_seed(42)
    normal = [b[2].tolist() for b in batch_checkpoint.DataLoader(Frames(), batch_size=16, shuffle=True,
                                                num_workers=4)]
    normal_rng = torch.get_rng_state()
    torch.manual_seed(42)
    loader, _, _ = epoch_loader(Frames(), 16, 4)
    assert [b[2].tolist() for b in loader] == normal
    assert torch.equal(torch.get_rng_state(), normal_rng)


def test_changed_manifest_rejected(monkeypatch, tmp_path):
    cfg, run, manifests = setup_trainer(monkeypatch, train_cv, tmp_path)

    def interrupt(state, path):
        save_checkpoint(state, path)
        if state.get("checkpoint_kind") == "batch":
            raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(train_cv, "save_checkpoint", interrupt)
        with pytest.raises(Interrupted):
            train_cv.main.__wrapped__(cfg)
    with (manifests / "s_train.csv").open("a") as stream:
        stream.write("\nnew row")
    with pytest.raises(RuntimeError, match="changed: train_manifest"):
        train_cv.main.__wrapped__(cfg)
    assert (run / "checkpoints/batch_last.pth").exists()


def test_atomic_failure_and_checkpoint_priority(monkeypatch, tmp_path):
    state = {"epoch": 2, "model_state_dict": {}, "optimizer_state_dict": {},
             "scaler_state_dict": {}, "rng": {}, "fingerprint": {},
             "best_val_mae": 1.0, "epochs_without_improvement": 0}
    last, batch = tmp_path / "last.pth", tmp_path / "batch_last.pth"
    save_checkpoint(dict(state, checkpoint_kind="epoch"), last)
    save_checkpoint(dict(state, checkpoint_kind="batch", completed_batches=5,
                         order=torch.arange(69), running=dict(loss=0, mae=0, rmse=0)), batch)
    assert select_checkpoint(tmp_path, 3)[0]["checkpoint_kind"] == "epoch"
    with monkeypatch.context() as patch:
        def fail(*args):
            raise OSError("interrupted write")
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="interrupted"):
            save_checkpoint(dict(state, epoch=3), last)
    assert load(last)["epoch"] == 2
    assert not last.with_suffix(".pth.tmp").exists()
    batch.write_bytes(b"truncated")
    assert select_checkpoint(tmp_path, 3)[0]["epoch"] == 2


def test_repeat_build_manifest(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    meta = {"data": []}
    for subject in ("6", "2"):
        meta["data"].append({
            "folder": subject, "exercise": "01", "n_valid_frames": 2,
            "frames": [{"id": i, "joints": {"angle": i + int(subject)}} for i in (2, 10)],
        })
        directory = Path("frames/rgb") / subject / "01"
        for camera in ("cam1", "cam0"):
            (directory / camera).mkdir(parents=True)
            for i in (10, 2):
                (directory / camera / f"{i}.png").touch()
    Path("meta.json").write_text(json.dumps(meta))
    Path("split.json").write_text(json.dumps({"train": ["2", "6"]}))
    cfg = OmegaConf.create({
        "training": {"checkpoint_save_every_batches": 1000},
        "project": {"name": "p", "run_name": "r"},
        "data": {"split_path": "split.json", "splits": ["train"], "split_name": "s",
                 "include_subjects": [], "include_exercises": [], "include_cameras": [],
                 "subject_to_folder": {"type": "identity"}, "metadata_json": "meta.json",
                 "dataset_root": "frames", "modality": "rgb", "frame_zfill": 0, "file_ext": "png",
                 "split_normalizer": "train", "normalization": {"function": "zscore"}},
    })
    build_manifest.main.__wrapped__(cfg)
    root = Path("data/manifests/p/rgb/s/r")
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    assert b"cam0" in before["s_train.csv"]
    original = os.listdir
    with monkeypatch.context() as patch:
        patch.setattr(os, "listdir", lambda path: list(reversed(original(path))))
        build_manifest.main.__wrapped__(cfg)
    assert before == {p.name: p.read_bytes() for p in root.iterdir()}


@pytest.mark.parametrize("trainer", [train_cv, train_final])
@pytest.mark.parametrize("phase", ["validation", "last_save"])
def test_resume_around_epoch_commit(monkeypatch, tmp_path, trainer, phase):
    cfg, run, _ = setup_trainer(monkeypatch, trainer, tmp_path)
    ckpt_dir = run / "checkpoints"
    Regressor.seen = []
    with monkeypatch.context() as patch:
        if phase == "validation":
            def forward(model, x):
                raise Interrupted
            original_forward = Regressor.forward
            patch.setattr(Regressor, "forward",
                          lambda model, x: original_forward(model, x) if model.training else forward(model, x))
        else:
            def interrupt(state, path):
                if Path(path).name == "last.pth":
                    raise Interrupted
                save_checkpoint(state, path)
            patch.setattr(trainer, "save_checkpoint", interrupt)
        with pytest.raises(Interrupted):
            trainer.main.__wrapped__(cfg)

    assert len(Regressor.seen) == 69
    assert not (ckpt_dir / "last.pth").exists()
    assert (ckpt_dir / "batch_last.pth").exists()
    assert (ckpt_dir / "epoch_1.pth").exists() == (phase == "last_save")
    trainer.main.__wrapped__(cfg)
    assert len(Regressor.seen) == 2 * 69
    assert (ckpt_dir / "last.pth").exists()
    assert not (ckpt_dir / "batch_last.pth").exists()
    log = (run / "logs/train_log.txt").read_text()
    assert log.count("[validation] Epoch 1:") == 1
    assert log.count("[validation] Epoch 2:") == 1


@pytest.mark.parametrize("trainer", [train_cv, train_final])
def test_batch_checkpoints_are_opt_in(monkeypatch, tmp_path, trainer):
    cfg, run, _ = setup_trainer(monkeypatch, trainer, tmp_path, interval=0)
    cfg.training.epochs = 1
    trainer.main.__wrapped__(cfg)
    checkpoint_dir = run / "checkpoints"
    assert not (checkpoint_dir / "batch_last.pth").exists()
    assert "checkpoint_kind" not in load(checkpoint_dir / "epoch_1.pth")
    assert (checkpoint_dir / "last.pth").exists() == (trainer is train_cv)
    assert "[batch]" not in (run / "logs/train_log.txt").read_text()
