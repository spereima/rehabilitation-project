# train.py
import os
import sys
import pandas as pd
import json
from omegaconf import DictConfig, OmegaConf
import hydra
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.models as tvm
from tqdm import tqdm

from src.utils.common import set_all_seeds
from src.models import get_model
from src.loss import get_loss
from src.metric import get_metric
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
    # Build logs folder and create train_log.txt file
    train_log_path = os.path.join("output", cfg.project.name, cfg.data.modality, cfg.data.split_name, cfg.project.run_name, "logs")
    train_log_file = os.path.join(train_log_path, "train_log.txt")
    os.makedirs(train_log_path, exist_ok=True)
    # Open train_log.txt file
    sys.stdout = open(train_log_file, "a")

    # Print config on screen and log file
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

    # Loop de entrenamiento
    # best_val_mae = float("inf")
    # for epoch in range(1, cfg.training.epochs + 1):
    # best_val_mae = float("inf")
    # start_epoch = 1

    # patience = 3
    # epochs_without_improvement = 0
    # min_delta = 0.01

    # checkpoint_path = os.path.join(
    #     "output",
    #     cfg.project.name,
    #     cfg.data.modality,
    #     cfg.data.split_name,
    #     cfg.project.run_name,
    #     "checkpoints",
    #     "best.pth"
    # )

    # if os.path.exists(checkpoint_path):
    #     checkpoint = torch.load(
    #         checkpoint_path,
    #         map_location=device,
    #         weights_only=False
    #     )

    #     model.load_state_dict(checkpoint["model_state_dict"])
    #     opt.load_state_dict(checkpoint["optimizer_state_dict"])
    #     scaler.load_state_dict(checkpoint["scaler_state_dict"])

    #     start_epoch = checkpoint["epoch"] + 1
    #     best_val_mae = checkpoint["best_val_mae"]

    #     print(f"Resuming training from epoch {start_epoch}")
    
    best_val_mae = float("inf")
    start_epoch = 1

    patience = 3
    min_delta = 0.01
    epochs_without_improvement = 0

    checkpoint_dir = os.path.join(
        "output",
        cfg.project.name,
        cfg.data.modality,
        cfg.data.split_name,
        cfg.project.run_name,
        "checkpoints"
    )

    os.makedirs(checkpoint_dir, exist_ok=True)

    last_checkpoint_path = os.path.join(
        checkpoint_dir, "last.pth"
    )

    best_checkpoint_path = os.path.join(
        checkpoint_dir, "best.pth"
    )

    if os.path.exists(last_checkpoint_path):
        checkpoint = torch.load(
            last_checkpoint_path,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        opt.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1
        best_val_mae = checkpoint["best_val_mae"]

        epochs_without_improvement = checkpoint[
            "epochs_without_improvement"
        ]

        print(
            f"Resuming training from epoch {start_epoch}"
        )

        print(
            f"Best validation MAE: {best_val_mae:.3f}"
        )

        print(
            f"Epochs without improvement: "
            f"{epochs_without_improvement}/{patience}"
        )

        if epochs_without_improvement >= patience:
            print("Early stopping already reached.")
            print("CV_FINISHED")
            sys.stdout.flush()
            sys.stdout.close()
            sys.stdout = sys.__stdout__
            return

    for epoch in range(start_epoch, cfg.training.epochs + 1):
        model.train()
        running = {"loss": 0.0, "mae": 0.0, "rmse": 0.0}
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.training.epochs}")

        for i, (x, y_norm, meta) in enumerate(pbar, start=1):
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
        
        # Print train epoch results
        n_batches = len(train_loader)
        print(f"[train] Epoch {epoch}: Loss={running['loss']/n_batches:.4f}, "
              f"MAE={running['mae']/n_batches:.3f}, RMSE={running['rmse']/n_batches:.3f}")
        
        # Log to tensorboard
        if tb_logger is not None:
            metrics = {
                "MAE": running['mae']/n_batches,
                "RMSE": running['rmse']/n_batches
            }
            tb_logger.log_epoch(cfg, epoch, running['loss']/n_batches, metrics)
            
        # Checkpoint saver
        if epoch % cfg.training.checkpoint_save_every == 0 or epoch == cfg.training.epochs:
            ckpt_path = os.path.join("output", cfg.project.name, cfg.data.modality, cfg.data.split_name, cfg.project.run_name, "checkpoints")
            os.makedirs(ckpt_path, exist_ok=True)
            ckpt_path = os.path.join(ckpt_path, f"epoch_{epoch}.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
            }, ckpt_path)
            print(f"[save] checkpoint -> {ckpt_path}")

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

                best_ckpt_dir = os.path.join(
                    "output",
                    cfg.project.name,
                    cfg.data.modality,
                    cfg.data.split_name,
                    cfg.project.run_name,
                    "checkpoints"
                )
                os.makedirs(best_ckpt_dir, exist_ok=True)

                best_ckpt_path = os.path.join(best_ckpt_dir, "best.pth")

                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_val_mae": best_val_mae,
                }, best_ckpt_path)

                print(f"[save] best checkpoint -> {best_ckpt_path}, MAE={best_val_mae:.3f}")
            else:
                epochs_without_improvement += 1

                print(
                    f"[early stopping] No improvement: "
                    f"{epochs_without_improvement}/{patience}"
                )
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_mae": best_val_mae,
            "epochs_without_improvement": epochs_without_improvement,
        }

        temporary_path = last_checkpoint_path + ".tmp"

        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, last_checkpoint_path)

        print(f"[save] last checkpoint -> {last_checkpoint_path}")

        if cfg.validation.enabled and epochs_without_improvement >= patience:
            print(
                f"[early stopping] Stopped at epoch {epoch}. "
                f"Best validation MAE: {best_val_mae:.3f}"
            )
            break



    print("CV_FINISHED")
    sys.stdout.flush()
    sys.stdout.close()
    sys.stdout = sys.__stdout__

if __name__ == "__main__":
    main()
