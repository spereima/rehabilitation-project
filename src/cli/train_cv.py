# train.py
import os
from contextlib import redirect_stdout
import json
from omegaconf import DictConfig, OmegaConf
import hydra
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.common import set_all_seeds
from src.utils.batch_checkpoint import (
    check_fingerprint, clear_batch, epoch_loader, fingerprint, restore_rng,
    rng_state, save_checkpoint, select_checkpoint, validate_batch,
)
from src.models import get_model
from src.loss import get_loss
from src.data.sils_folder_dataset import SilsFolderDataset  # dataset que carga desde CSVs
from src.data.rgb_folder_dataset import RGBFolderDataset
from src.logging.tensorboard_logger import TBLogger


# ───────────────────────────── Métricas simples ─────────────────────────────
def mae(y, yhat):
    return torch.mean(torch.abs(yhat - y))

def rmse(y, yhat):
    return torch.sqrt(torch.mean((yhat - y) ** 2))


# ───────────────────────────── Entrenamiento ─────────────────────────────
@hydra.main(config_path="../../conf", config_name="default", version_base="1.3")
def main(cfg: DictConfig):
    log_dir = os.path.join("output", cfg.project.name, cfg.data.modality,
                           cfg.data.split_name, cfg.project.run_name, "logs")
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "train_log.txt"), "a", buffering=1) as log:
        with redirect_stdout(log):
            train(cfg)


def train(cfg):
    # Print the config to the run log
    print("CONFIG:\n", OmegaConf.to_yaml(cfg))
    
    set_all_seeds(cfg.training.seed)

    # device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")
    # device_str = "cuda" if device.type == "cuda" else "cpu"
    if cfg.training.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif cfg.training.device == "mps" and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    device_str = device.type
    print(f"Using device: {device}")

    # Create Tensorboard object
    if cfg.logging.tensorboard_log:
        tb_logger = TBLogger(cfg)
    else:
        tb_logger = None

    # Dataset de entrenamiento (ya normalizado)
    manifests_dir = 'data/manifests'
    csv_path = os.path.join(manifests_dir, cfg.project.name, cfg.data.modality, cfg.data.split_name, cfg.project.run_name)
    train_csv = os.path.join(csv_path, f"{cfg.data.split_name}_train.csv")
    assert os.path.exists(train_csv), f"Manifest CSV no encontrado: {train_csv}"

    # Cargar datos de desnormalización
    denorm_params_path = os.path.join(csv_path, f"{cfg.data.split_name}_norm_params.json")
    assert os.path.exists(denorm_params_path), f"Parámetros de normalización no encontrados: {denorm_params_path}"
    norm_params = {}
    with open(denorm_params_path, "r") as f:
        norm_params = json.load(f)

    # TODO - Cambiar al que venga de config
    # train_ds = RGBFolderDataset(cfg, active_split="train")
    DatasetClass = SilsFolderDataset if cfg.data.dataset_loader == "SilsFolderDataset" else RGBFolderDataset
    train_ds = DatasetClass(cfg, active_split="train")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        pin_memory=True,
        drop_last=False
    )

    # Modelo y optimizador
    model = get_model(cfg.model)
    model = model(cfg.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    # scaler = torch.amp.GradScaler(enabled=cfg.training.amp)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=cfg.training.amp and device.type == "cuda"
    )

    # Loss function
    loss_fn = get_loss(cfg.loss)

    checkpoint_dir = os.path.join(
        "output", cfg.project.name, cfg.data.modality, cfg.data.split_name,
        cfg.project.run_name, "checkpoints"
    )
    os.makedirs(checkpoint_dir, exist_ok=True)
    last_checkpoint_path = os.path.join(checkpoint_dir, "last.pth")
    batch_checkpoint_path = os.path.join(checkpoint_dir, "batch_last.pth")
    batch_interval = int(cfg.training.get("checkpoint_save_every_batches", 0))
    if batch_interval < 0:
        raise ValueError("training.checkpoint_save_every_batches must be non-negative")

    n_batches = len(train_loader)
    if not n_batches:
        raise ValueError("The training manifest has no batches")

    best_val_mae = float("inf")
    epochs_without_improvement = 0
    patience, min_delta = 3, 0.01
    start_epoch = 1
    partial = None
    checkpoint, checkpoint_source = select_checkpoint(
        checkpoint_dir, cfg.training.epochs, legacy_archives=False)
    # Operational settings may change without affecting today's deterministic
    # datasets. Hash the ordered CSV bytes, not just the set of frame IDs.
    inputs = None
    if batch_interval or (checkpoint is not None and "fingerprint" in checkpoint):
        critical = OmegaConf.to_container(cfg, resolve=True)
        critical = {key: critical[key] for key in
                    ("project", "data", "model", "loss", "training", "validation")}
        for key in ("checkpoint_save_every_batches", "checkpoint_save_every", "num_workers"):
            critical["training"].pop(key, None)
        critical["trainer"] = "cv"
        critical["actual_device"] = device.type
        val_csv = os.path.join(csv_path, f"{cfg.data.split_name}_val.csv")
        inputs = fingerprint(critical, train_csv, denorm_params_path,
                             val_csv if cfg.validation.enabled else None)

    if checkpoint is not None:
        check_fingerprint(checkpoint, inputs)
        is_batch = checkpoint.get("checkpoint_kind") == "batch"
        if is_batch:
            validate_batch(checkpoint, len(train_ds), n_batches)
            if not batch_interval:
                raise RuntimeError("Enable training.checkpoint_save_every_batches to resume the partial epoch.")
        model.load_state_dict(checkpoint["model_state_dict"])
        opt.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"] + (not is_batch)
        best_val_mae = checkpoint.get("best_val_mae", best_val_mae)
        epochs_without_improvement = checkpoint.get("epochs_without_improvement", 0)
        if "rng" in checkpoint:
            restore_rng(checkpoint["rng"], device)
        if is_batch:
            partial = {key: checkpoint[key] for key in ("running", "completed_batches", "order")}
            print(f"[resume] Epoch {start_epoch}, after batch {partial['completed_batches']}/{n_batches}")
        else:
            print(f"[resume] From epoch {start_epoch}")
            if checkpoint.get("checkpoint_kind") == "epoch" and checkpoint_source.name != "last.pth":
                # A crash between committing the archive and last.pth must not
                # leave last.pth pointing at a previous epoch.
                save_checkpoint(checkpoint, last_checkpoint_path)
            clear_batch(batch_checkpoint_path)
        del checkpoint
    if epochs_without_improvement >= patience:
        print("Early stopping already reached.")
        print("CV_FINISHED")
        return

    def training_state(epoch):
        return {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
        }

    def resume_state(epoch, kind):
        return {
            **training_state(epoch),
            "checkpoint_kind": kind,
            "fingerprint": inputs,
            "rng": rng_state(device),
            "best_val_mae": best_val_mae,
            "epochs_without_improvement": epochs_without_improvement,
        }

    for epoch in range(start_epoch, cfg.training.epochs + 1):
        model.train()
        running = partial["running"].copy() if partial else {"loss": 0.0, "mae": 0.0, "rmse": 0.0}
        completed = 0
        loader = train_loader
        if batch_interval:
            loader, order, completed = epoch_loader(
                train_ds, cfg.training.batch_size, cfg.training.num_workers, partial
            )
        partial = None
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{cfg.training.epochs}",
                    total=n_batches, initial=completed)

        for i, (x, y_norm, meta) in enumerate(pbar, start=completed + 1):
            x = x.to(device)
            y = y_norm.to(device).float()   # target ya normalizado

            opt.zero_grad(set_to_none=True)
            # with torch.amp.autocast(device_type=device_str, enabled=cfg.training.amp):
            with torch.amp.autocast(
                device_type=device_str,
                enabled=cfg.training.amp and device.type == "cuda"
            ):
                y_pred = model(x)
                loss = loss_fn(y_pred, y)

            scaler.scale(loss).backward()
            if cfg.training.grad_clip and cfg.training.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
            scaler.step(opt)
            scaler.update()

            # Desnormalizar y calcular las métricas
            with torch.no_grad():
                y_denorm = y * norm_params["std"] + norm_params["mean"]
                # y_pred_denorm = y_pred * norm_params["std"] + norm_params["mean"]
                y_pred_denorm = y_pred.float() * norm_params["std"] + norm_params["mean"]

                mae_v = mae(y_denorm, y_pred_denorm)
                rmse_v = rmse(y_denorm, y_pred_denorm)

            # running["loss"]  += float(loss)
            running["loss"] += loss.detach().item()
            running["mae"]   += float(mae_v)
            running["rmse"]  += float(rmse_v)

            # Logging screen and log file
            if i % cfg.logging.print_every == 0:
                pbar.set_postfix({
                    "loss": f"{running['loss']/i:.4f}",
                    "MAE": f"{running['mae']/i:.3f}",
                    "RMSE": f"{running['rmse']/i:.3f}",
                })
        
            if batch_interval and (i % batch_interval == 0 or i == n_batches):
                save_checkpoint({
                    **resume_state(epoch, "batch"),
                    "completed_batches": i,
                    "running": running.copy(),
                    "order": order,
                }, batch_checkpoint_path)
                print(f"[batch] Epoch {epoch}/{cfg.training.epochs} Batch {i}/{n_batches}: "
                      f"Loss={running['loss']/i:.4f}, MAE={running['mae']/i:.3f}, "
                      f"RMSE={running['rmse']/i:.3f}; saved checkpoint -> {batch_checkpoint_path}")

        # Print train epoch results
        print(f"[train] Epoch {epoch}: Loss={running['loss']/n_batches:.4f}, "
              f"MAE={running['mae']/n_batches:.3f}, RMSE={running['rmse']/n_batches:.3f}")
        
        # Log to tensorboard
        if tb_logger is not None:
            metrics = {
                "MAE": running['mae']/n_batches,
                "RMSE": running['rmse']/n_batches
            }
            tb_logger.log_epoch(cfg, epoch, running['loss']/n_batches, metrics)
            
        archive_epoch = (epoch % cfg.training.checkpoint_save_every == 0
                         or epoch == cfg.training.epochs)
        archive_path = os.path.join(checkpoint_dir, f"epoch_{epoch}.pth")
        if archive_epoch and not batch_interval:
            save_checkpoint(training_state(epoch), archive_path)
            print(f"[save] checkpoint -> {archive_path}")

        # Validation
        if cfg.validation.enabled and (epoch % cfg.validation.every_n_epochs == 0 or epoch == cfg.training.epochs):
            # val_ds = RGBFolderDataset(cfg, active_split="val") # TODO - Cambiar al que venga de config
            val_ds = DatasetClass(cfg, active_split="val")
            val_loader = DataLoader(
                val_ds,
                batch_size=cfg.training.batch_size,
                shuffle=False,
                num_workers=cfg.training.num_workers,
                pin_memory=True,
                drop_last=False
            )

            model.eval()
            val_running = {"loss": 0.0, "mae": 0.0}
            val_squared_error = 0.0
            val_prediction_count = 0
            with torch.no_grad():
                for x_val, y_val_norm, meta_val in tqdm(val_loader, desc=f"Validation Epoch {epoch}"):
                    x_val = x_val.to(device)
                    y_val = y_val_norm.to(device).float()

                    # with torch.amp.autocast(device_type=device_str, enabled=cfg.training.amp):
                    with torch.amp.autocast(
                        device_type=device_str,
                        enabled=cfg.training.amp and device.type == "cuda"
                    ):
                        y_val_pred = model(x_val)
                        val_loss = F.mse_loss(y_val_pred, y_val)

                    # Desnormalizar y calcular las métricas
                    y_val_denorm = y_val * norm_params["std"] + norm_params["mean"]
                    # y_val_pred_denorm = y_val_pred * norm_params["std"] + norm_params["mean"]
                    y_val_pred_denorm = y_val_pred.float() * norm_params["std"] + norm_params["mean"]

                    val_mae_v = mae(y_val_denorm, y_val_pred_denorm)
                    val_error = y_val_pred_denorm - y_val_denorm
                    val_squared_error += val_error.square().sum(dtype=torch.float64).item()
                    val_prediction_count += val_error.numel()

                    val_running["loss"] += float(val_loss)
                    # val_running["mae"] += float(val_mae_v)
                    val_running["mae"] += float(val_mae_v) * x_val.size(0)

            n_val_batches = len(val_loader)
            current_val_mae = val_running["mae"] / len(val_ds)
            current_val_rmse = (val_squared_error / val_prediction_count) ** 0.5
            print(f"[validation] Epoch {epoch}: Loss={val_running['loss']/n_val_batches:.4f}, "
                f"MAE={current_val_mae:.3f}, RMSE={current_val_rmse:.3f}")
            # current_val_mae = val_running["mae"] / n_val_batches

            if current_val_mae < best_val_mae - min_delta:
                best_val_mae = current_val_mae
                epochs_without_improvement = 0

                best_ckpt_path = os.path.join(checkpoint_dir, "best.pth")
                save_checkpoint({
                    **training_state(epoch),
                    "best_val_mae": best_val_mae,
                }, best_ckpt_path)

                print(f"[save] best checkpoint -> {best_ckpt_path}, MAE={best_val_mae:.3f}")
            else:
                epochs_without_improvement += 1

                print(
                    f"[early stopping] No improvement: "
                    f"{epochs_without_improvement}/{patience}"
                )
        if batch_interval:
            state = resume_state(epoch, "epoch")
            if archive_epoch:
                save_checkpoint(state, archive_path)
                print(f"[save] checkpoint -> {archive_path}")
            save_checkpoint(state, last_checkpoint_path)
            del state
            print(f"[save] last checkpoint -> {last_checkpoint_path}")
            clear_batch(batch_checkpoint_path)
        else:
            save_checkpoint({
                **training_state(epoch),
                "best_val_mae": best_val_mae,
                "epochs_without_improvement": epochs_without_improvement,
            }, last_checkpoint_path)
            print(f"[save] last checkpoint -> {last_checkpoint_path}")

        if cfg.validation.enabled and epochs_without_improvement >= patience:
            print(
                f"[early stopping] Stopped at epoch {epoch}. "
                f"Best validation MAE: {best_val_mae:.3f}"
            )
            break

    print("CV_FINISHED")


if __name__ == "__main__":
    main()
