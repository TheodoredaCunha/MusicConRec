import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from tqdm import tqdm
import json
import os
import random
import math
import numpy as np

from dataset import MusicBenchDataset, collate_fn
from model.model import MusicConRec
from loss.ntxent import moco_contrastive_loss
from loss.recon import multi_scale_stft_loss

import warnings



def warn_with_traceback(message, category, filename, lineno, file=None, line=None):
    import traceback
    traceback.print_stack()
    print(f"{filename}:{lineno}: {category.__name__}: {message}")

warnings.showwarning = warn_with_traceback

warnings.filterwarnings(
    "ignore",
    message=".*TorchCodec.*"
)

warnings.filterwarnings(
    "ignore",
    message=".*StreamingMediaDecoder.*"
)




def get_env_paths():
    is_sagemaker = "SM_MODEL_DIR" in os.environ

    if is_sagemaker:
        print("Running in SageMaker")

        train_dir = os.environ.get("SM_CHANNEL_TRAIN")
        val_dir = os.environ.get("SM_CHANNEL_VALIDATION")
        model_dir = os.environ.get("SM_MODEL_DIR")
        log_dir = "/opt/ml/output/tensorboard"

    else:
        print("Running locally")

        train_dir = "./dataset"
        val_dir = "./dataset"
        model_dir = "./outputs"
        log_dir = "./runs"

        os.makedirs(model_dir, exist_ok=True)

    os.makedirs(log_dir, exist_ok=True)

    return train_dir, val_dir, model_dir, log_dir


def build_scheduler(optimizer, hp):
    scheduler_cfg = hp.get("lr_scheduler", {})
    scheduler_type = scheduler_cfg.get("type", "none").lower()

    if scheduler_type == "steplr":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_cfg.get("step_size", 10),
            gamma=scheduler_cfg.get("gamma", 0.1)
        )

    if scheduler_type == "multisteplr":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=scheduler_cfg.get("milestones", [10, 20, 30]),
            gamma=scheduler_cfg.get("gamma", 0.1)
        )

    if scheduler_type == "cosineannealinglr":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=scheduler_cfg.get("T_max", hp.get("epochs", 50)),
            eta_min=scheduler_cfg.get("eta_min", 0.0)
        )

    if scheduler_type == "reducelronplateau":
        kwargs = {
            "mode": scheduler_cfg.get("mode", "min"),
            "factor": scheduler_cfg.get("factor", 0.1),
            "patience": scheduler_cfg.get("patience", 3),
            "threshold": scheduler_cfg.get("threshold", 1e-4),
            "min_lr": scheduler_cfg.get("min_lr", 0.0),
            "cooldown": scheduler_cfg.get("cooldown", 0),
        }
        if "verbose" in torch.optim.lr_scheduler.ReduceLROnPlateau.__init__.__code__.co_varnames:
            kwargs["verbose"] = scheduler_cfg.get("verbose", False)
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **kwargs)

    return None


def build_stage1_optimizer(model, hp):
    learning_rates = {
        "other": hp["learning_rate"],
        "encoder": hp.get("encoder_learning_rate", hp["learning_rate"]),
        "decoder": hp.get("decoder_learning_rate", hp["learning_rate"]),
    }
    for name, rate in learning_rates.items():
        if (isinstance(rate, bool) or not isinstance(rate, (int, float))
                or not math.isfinite(rate) or rate < 0):
            raise ValueError(f"{name} learning rate must be a finite non-negative number")

    parameters = {name: [] for name in learning_rates}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("encodec.encoder."):
            parameters["encoder"].append(parameter)
        elif name.startswith("encodec.decoder."):
            parameters["decoder"].append(parameter)
        else:
            parameters["other"].append(parameter)

    return torch.optim.AdamW(
        [
            {"params": parameters[name], "lr": rate, "name": name}
            for name, rate in learning_rates.items() if parameters[name]
        ],
        weight_decay=1e-4,
    )


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # try:
    #     torch.use_deterministic_algorithms(True, warn_only=True)
    # except Exception:
    #     pass


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % (2**32 - 1)
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def set_encodec_freeze_fractions(encodec, encoder_fraction, decoder_fraction):
    for name, fraction in (("encoder", encoder_fraction), ("decoder", decoder_fraction)):
        if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
                or not math.isfinite(fraction) or not 0 <= fraction <= 1):
            raise ValueError(f"encodec_{name}_freeze_fraction must be a number between 0 and 1")

    for name, fraction in (("encoder", encoder_fraction), ("decoder", decoder_fraction)):
        layers = getattr(encodec, name).layers
        parameter_layers = [layer for layer in layers if any(True for _ in layer.parameters())]
        frozen_layers = int(fraction * len(parameter_layers))
        for index, layer in enumerate(parameter_layers):
            for param in layer.parameters():
                param.requires_grad = index >= frozen_layers
        frozen_params = sum(p.numel() for p in getattr(encodec, name).parameters() if not p.requires_grad)
        total_params = sum(p.numel() for p in getattr(encodec, name).parameters())
        print(f"Encodec {name}: froze {frozen_layers}/{len(parameter_layers)} parameterized layers "
              f"({frozen_params:,}/{total_params:,} parameters)")


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.autograd.set_detect_anomaly(True)

    # =========================
    # HYPERPARAMETERS
    # =========================
    with open("training_hyperparam.json", "r") as f:
        hp = json.load(f)

    epochs = hp["epochs"]
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs must be a positive integer")
    momentum = hp.get("moco_momentum", 0.999)
    queue_size = hp.get("queue_size", 4096)

    use_chord_beat_encoder = hp.get("use_chord_beat_encoder", True)
    if not isinstance(use_chord_beat_encoder, bool):
        raise ValueError("use_chord_beat_encoder must be a boolean")
    if not use_chord_beat_encoder and hp["lambda_recon"] <= 0:
        raise ValueError("lambda_recon must be positive for reconstruction-only training")

    encoder_fraction = hp.get("encodec_encoder_freeze_fraction", 1.0)
    decoder_fraction = hp.get("encodec_decoder_freeze_fraction", 0.0)

    seed = int(hp.get("seed", 42))
    set_seed(seed)
    dl_generator = torch.Generator()
    dl_generator.manual_seed(seed)

    # =========================
    # PATHS (AUTO SWITCH)
    # =========================
    train_dir, val_dir, model_dir, log_dir = get_env_paths()

    run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(log_dir=os.path.join(log_dir, run_name))

    if use_chord_beat_encoder:
        print("Training using MoCo-style contrastive loss with queue size:", queue_size)
        print("Momentum (EMA) coefficient:", momentum)
    else:
        print("Training reconstruction-only without the chord-beat encoder")
        print("Audio embedding, pooling, and projection weights are not trained by reconstruction")
    print("Train dir:", train_dir)
    print("Val dir:", val_dir)
    print("Model dir:", model_dir)

    # =========================
    # DATASETS
    # =========================
    train_dataset = MusicBenchDataset(
        hp['traindata_dir'], train_dir, augment=True,
        use_chord_beat_encoder=use_chord_beat_encoder
    )
    val_dataset = MusicBenchDataset(
        hp['valdata_dir'], val_dir, augment=False,
        use_chord_beat_encoder=use_chord_beat_encoder
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=hp["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=hp["num_workers"],
        worker_init_fn=worker_init_fn,
        generator=dl_generator,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=hp["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=hp["num_workers"],
        worker_init_fn=worker_init_fn,
        generator=dl_generator,
        pin_memory=True
    )

    # =========================
    # MODEL
    # =========================
    model = MusicConRec(
        momentum=momentum,
        queue_size=queue_size,
        train_encodec=True,
        use_chord_beat_encoder=use_chord_beat_encoder
    ).to(device)

    print("Stage 1: {} training for up to {} epochs with partial Encodec unfreeze".format(
        "joint recon + contrastive" if use_chord_beat_encoder else "reconstruction-only",
        epochs,
    ))

    set_encodec_freeze_fractions(model.encodec, encoder_fraction, decoder_fraction)
    encoder_trainable = any(p.requires_grad for p in model.encodec.encoder.parameters())
    decoder_trainable = any(p.requires_grad for p in model.encodec.decoder.parameters())
    if encoder_trainable and hp["lambda_recon"] <= 0:
        raise ValueError("lambda_recon must be positive to train the Encodec encoder")
    if not use_chord_beat_encoder and not (encoder_trainable or decoder_trainable):
        raise ValueError("Reconstruction-only training requires an unfrozen Encodec encoder or decoder layer")

    optimizer = build_stage1_optimizer(model, hp)

    scheduler = build_scheduler(optimizer, hp)

    best_val_recon = float('inf')
    patience = 5
    patience_counter = 0
    best_stage1_path = os.path.join(
        model_dir, "best_model_stage1.pth" if use_chord_beat_encoder
        else "best_model_reconstruction_only.pth"
    )

    for epoch in range(epochs):
        print("epoch ", epoch)

        model.train()
        train_loss = 0
        train_contrastive = 0
        train_recon = 0

        for audio, chord_beats in tqdm(train_loader, desc=f"Train Stage 1 Epoch {epoch}"):
            audio = audio.to(device)
            if use_chord_beat_encoder:
                chord_beats = chord_beats.to(device)

            output = model(audio, chord_beats)
            x_recon = output['x_recon']
            if use_chord_beat_encoder:
                model.update_momentum_encoders()
                k_audio, k_chord = model.forward_momentum(audio, chord_beats)
                contrastive_loss = moco_contrastive_loss(
                    output['z_audio'], output['z_chord'], k_audio, k_chord,
                    model.queue_audio, model.queue_chord,
                    temperature=hp["ntxent_temperature"],
                )

            x = audio.squeeze(1)
            x_hat = x_recon.squeeze(1)
            recon_loss = multi_scale_stft_loss(x, x_hat)

            loss = hp["lambda_recon"] * recon_loss
            if use_chord_beat_encoder:
                loss = loss + hp["lambda_contrastive"] * contrastive_loss

            if torch.isnan(loss) or torch.isinf(loss):
                print("LOSS IS NAN or INF")
                if use_chord_beat_encoder:
                    print("contrastive", contrastive_loss.item())
                print("recon", recon_loss.item())
                exit(1)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=hp.get("max_grad_norm", 1.0))
            optimizer.step()
            if use_chord_beat_encoder:
                model.update_moco_queue(k_audio, k_chord)

            train_loss += loss.item()
            if use_chord_beat_encoder:
                train_contrastive += contrastive_loss.item()
            train_recon += recon_loss.item()

        train_loss /= len(train_loader)
        train_contrastive /= len(train_loader)
        train_recon /= len(train_loader)

        writer.add_scalar("Loss/Train_Total", train_loss, epoch)
        if use_chord_beat_encoder:
            writer.add_scalar("Loss/Train_Contrastive", train_contrastive, epoch)
        writer.add_scalar("Loss/Train_Reconstruction", train_recon, epoch)

        model.eval()
        val_loss = 0
        val_contrastive = 0
        val_recon = 0

        with torch.no_grad():
            for audio, chord_beats in tqdm(val_loader, desc=f"Val Stage 1 Epoch {epoch}"):
                audio = audio.to(device)
                if use_chord_beat_encoder:
                    chord_beats = chord_beats.to(device)

                output = model(audio, chord_beats)
                x_recon = output['x_recon']
                if use_chord_beat_encoder:
                    k_audio, k_chord = model.forward_momentum(audio, chord_beats)
                    contrastive_loss = moco_contrastive_loss(
                        output['z_audio'], output['z_chord'], k_audio, k_chord,
                        model.queue_audio, model.queue_chord,
                        temperature=hp["ntxent_temperature"],
                    )

                recon_loss = multi_scale_stft_loss(
                    audio.squeeze(1),
                    x_recon.squeeze(1)
                )

                loss = hp["lambda_recon"] * recon_loss
                if use_chord_beat_encoder:
                    loss = loss + hp["lambda_contrastive"] * contrastive_loss

                if torch.isnan(loss) or torch.isinf(loss):
                    print("VALIDATION LOSS IS NAN or INF")
                    if use_chord_beat_encoder:
                        print("contrastive", contrastive_loss.item())
                    print("recon", recon_loss.item())
                    exit(1)

                val_loss += loss.item()
                if use_chord_beat_encoder:
                    val_contrastive += contrastive_loss.item()
                val_recon += recon_loss.item()

        val_loss /= len(val_loader)
        val_contrastive /= len(val_loader)
        val_recon /= len(val_loader)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        writer.add_scalar("Loss/Val_Total", val_loss, epoch)
        if use_chord_beat_encoder:
            writer.add_scalar("Loss/Val_Contrastive", val_contrastive, epoch)
        writer.add_scalar("Loss/Val_Reconstruction", val_recon, epoch)
        writer.add_scalar("Training/Learning_Rate", optimizer.param_groups[0]["lr"], epoch)
        for group in optimizer.param_groups:
            writer.add_scalar(f"Training/Learning_Rate_{group['name']}", group["lr"], epoch)

        train_recon_weighted = hp["lambda_recon"] * train_recon
        val_recon_weighted = hp["lambda_recon"] * val_recon
        print(
            f"Epoch {epoch} | Train Total: {train_loss:.4f} | "
            + (f"Train Contrastive: {train_contrastive:.4f} | " if use_chord_beat_encoder else "")
            +
            f"Train λ*Recon: {train_recon_weighted:.4f} | "
            f"Val Total: {val_loss:.4f} | "
            + (f"Val Contrastive: {val_contrastive:.4f} | " if use_chord_beat_encoder else "")
            +
            f"Val λ*Recon: {val_recon_weighted:.4f}"
        )

        if val_recon < best_val_recon:
            best_val_recon = val_recon
            patience_counter = 0
            torch.save(model.state_dict(), best_stage1_path)
            print(f"✓ Best stage 1 model saved (val_recon: {val_recon:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Stage 1 early stopping: validation reconstruction loss did not improve for {patience} epochs")
                break

    if not use_chord_beat_encoder:
        writer.close()
        final_model_path = os.path.join(model_dir, "final_model_reconstruction_only.pth")
        torch.save(model.state_dict(), final_model_path)
        print(f"Final reconstruction-only model saved to: {final_model_path}")
        print(f"Best reconstruction validation loss: {best_val_recon:.4f}")
        return

    model.load_state_dict(torch.load(best_stage1_path, map_location=device, weights_only=True))
    print(f"Restored best stage 1 reconstruction checkpoint: {best_stage1_path}")
    print(f"Stage 2: contrastive-only training for up to {epochs} epochs with Encodec frozen")
    for p in model.encodec.parameters():
        p.requires_grad = False
    for p in model.code_embedding.parameters():
        p.requires_grad = True
    for p in model.audio_pool.parameters():
        p.requires_grad = True
    for p in model.audio_proj.parameters():
        p.requires_grad = True
    for p in model.chord_encoder.parameters():
        p.requires_grad = True

    trainable_params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=hp["learning_rate"],
        weight_decay=1e-4
    )

    if scheduler is not None:
        scheduler = build_scheduler(optimizer, hp)

    best_stage2_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(epochs):
        epoch_global = epochs + epoch
        print("epoch ", epoch_global)

        model.train()
        train_loss = 0
        train_contrastive = 0
        train_recon = 0

        for audio, chord_beats in tqdm(train_loader, desc=f"Train Stage 2 Epoch {epoch}"):
            audio = audio.to(device)
            chord_beats = chord_beats.to(device)

            output = model(audio, chord_beats)
            x_recon = output['x_recon']
            z_audio = output['z_audio']
            z_chord = output['z_chord']

            model.update_momentum_encoders()
            k_audio, k_chord = model.forward_momentum(audio, chord_beats)

            contrastive_loss = moco_contrastive_loss(
                z_audio,
                z_chord,
                k_audio,
                k_chord,
                model.queue_audio,
                model.queue_chord,
                temperature=hp["ntxent_temperature"],
            )

            x = audio.squeeze(1)
            x_hat = x_recon.squeeze(1)
            recon_loss = multi_scale_stft_loss(x, x_hat)

            loss = hp["lambda_contrastive"] * contrastive_loss

            if torch.isnan(loss) or torch.isinf(loss):
                print("LOSS IS NAN or INF")
                print("contrastive", contrastive_loss.item())
                print("recon", recon_loss.item())
                exit(1)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=hp.get("max_grad_norm", 1.0))
            optimizer.step()
            model.update_moco_queue(k_audio, k_chord)

            train_loss += loss.item()
            train_contrastive += contrastive_loss.item()
            train_recon += recon_loss.item()

        train_loss /= len(train_loader)
        train_contrastive /= len(train_loader)
        train_recon /= len(train_loader)

        writer.add_scalar("Loss/Train_Total", train_loss, epoch_global)
        writer.add_scalar("Loss/Train_Contrastive", train_contrastive, epoch_global)
        writer.add_scalar("Loss/Train_Reconstruction", train_recon, epoch_global)

        model.eval()
        val_loss = 0
        val_contrastive = 0
        val_recon = 0

        with torch.no_grad():
            for audio, chord_beats in tqdm(val_loader, desc=f"Val Stage 2 Epoch {epoch}"):
                audio = audio.to(device)
                chord_beats = chord_beats.to(device)

                output = model(audio, chord_beats)
                x_recon = output['x_recon']
                z_audio = output['z_audio']
                z_chord = output['z_chord']

                k_audio, k_chord = model.forward_momentum(audio, chord_beats)
                contrastive_loss = moco_contrastive_loss(
                    z_audio,
                    z_chord,
                    k_audio,
                    k_chord,
                    model.queue_audio,
                    model.queue_chord,
                    temperature=hp["ntxent_temperature"],
                )
                recon_loss = multi_scale_stft_loss(audio.squeeze(1), x_recon.squeeze(1))

                loss = hp["lambda_contrastive"] * contrastive_loss

                if torch.isnan(loss) or torch.isinf(loss):
                    print("VALIDATION LOSS IS NAN or INF")
                    print("contrastive", contrastive_loss.item())
                    print("recon", recon_loss.item())
                    exit(1)

                val_loss += loss.item()
                val_contrastive += contrastive_loss.item()
                val_recon += recon_loss.item()

        val_loss /= len(val_loader)
        val_contrastive /= len(val_loader)
        val_recon /= len(val_loader)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        writer.add_scalar("Loss/Val_Total", val_loss, epoch_global)
        writer.add_scalar("Loss/Val_Contrastive", val_contrastive, epoch_global)
        writer.add_scalar("Loss/Val_Reconstruction", val_recon, epoch_global)
        writer.add_scalar("Training/Learning_Rate", optimizer.param_groups[0]["lr"], epoch_global)

        train_recon_weighted = hp["lambda_recon"] * train_recon
        val_recon_weighted = hp["lambda_recon"] * val_recon
        print(
            f"Epoch {epoch_global} | Train Total: {train_loss:.4f} | "
            f"Train Contrastive: {train_contrastive:.4f} | "
            f"Train λ*Recon: {train_recon_weighted:.4f} | "
            f"Val Total: {val_loss:.4f} | "
            f"Val Contrastive: {val_contrastive:.4f} | "
            f"Val λ*Recon: {val_recon_weighted:.4f}"
        )

        if val_loss < best_stage2_val_loss:
            best_stage2_val_loss = val_loss
            patience_counter = 0
            best_model_path = os.path.join(model_dir, "best_model_stage2.pth")
            torch.save(model.state_dict(), best_model_path)
            print(f"✓ Best stage 2 model saved (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch} epochs in stage 2")
                break

    writer.close()
    final_model_path = os.path.join(model_dir, "final_model.pth")
    torch.save(model.state_dict(), final_model_path)
    print(f"Final model saved to: {final_model_path}")
    print(f"Best stage 1 model: {os.path.join(model_dir, 'best_model_stage1.pth')}")
    print(f"Best stage 2 model: {os.path.join(model_dir, 'best_model_stage2.pth')}")
    print(f"Best stage 1 validation reconstruction loss: {best_val_recon:.4f}")
    print(f"Best stage 2 weighted validation contrastive loss: {best_stage2_val_loss:.4f}")