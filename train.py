import os
import argparse
import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from config import model_config, train_config, scheduler_config
from clip import clip
from encoder import vae_encoder
from diffusion import diffusion, time_embedding
from ddpm_scheduler import ddpm_scheduler
from dataset import text_image_dataset, synthetic_dataset


def get_time_embedding(timestep, n_embed=320):
    half_dim = n_embed // 2
    frequencies = torch.exp(
        -math.log(10000) * torch.arange(half_dim, dtype=torch.float32, device=timestep.device) / half_dim
    )
    angles = timestep.float().unsqueeze(-1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
    return embedding


class exponential_moving_average:
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1.0 - self.decay) * param.data

    def apply(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name])

    def restore(self, model):
        pass


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    m_config = model_config()
    t_config = train_config(
        learning_rate=args.lr,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        mixed_precision=args.amp,
    )
    s_config = scheduler_config()

    scheduler = ddpm_scheduler(
        num_train_timesteps=s_config.num_train_timesteps,
        beta_start=s_config.beta_start,
        beta_end=s_config.beta_end,
        beta_schedule=s_config.beta_schedule,
    )

    clip_model = clip().to(device)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad = False

    vae = vae_encoder().to(device)
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False

    unet = diffusion().to(device)

    if args.pretrained_ckpt and os.path.exists(args.pretrained_ckpt):
        from model_loader import preload_models
        models = preload_models(args.pretrained_ckpt, device=device)
        clip_model.load_state_dict(models["clip"].state_dict(), strict=False)
        vae.load_state_dict(models["encoder"].state_dict(), strict=False)
        unet.load_state_dict(models["diffusion"].state_dict(), strict=False)
        print(f"Loaded pretrained weights from {args.pretrained_ckpt}")

    optimizer = torch.optim.AdamW(
        unet.parameters(),
        lr=t_config.learning_rate,
        weight_decay=t_config.weight_decay,
        betas=(0.9, 0.999),
    )

    total_steps = t_config.num_epochs * (args.dataset_size // t_config.batch_size)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    scaler = GradScaler(enabled=t_config.mixed_precision)
    ema = exponential_moving_average(unet, decay=t_config.ema_decay)

    if args.use_synthetic:
        dataset = synthetic_dataset(
            num_samples=args.dataset_size,
            latent_channels=m_config.latent_channels,
            latent_size=m_config.latent_size,
            max_seq_len=m_config.max_seq_len,
        )
    else:
        from tokenizer import tokenizer as tok_class
        tok = tok_class(args.vocab_path, args.merges_path)
        dataset = text_image_dataset(
            image_dir=args.image_dir,
            metadata_csv=args.metadata_csv,
            tokenizer_instance=tok,
            image_size=m_config.image_size,
            max_seq_len=m_config.max_seq_len,
        )

    dataloader = DataLoader(
        dataset,
        batch_size=t_config.batch_size,
        shuffle=True,
        num_workers=t_config.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    loss_history = []
    global_step = 0

    for epoch in range(t_config.num_epochs):
        unet.train()
        epoch_loss = 0.0
        num_batches = 0

        progress = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{t_config.num_epochs}")
        for batch_idx, (latents_or_images, tokens) in enumerate(progress):
            latents_or_images = latents_or_images.to(device)
            tokens = tokens.to(device)

            if args.use_synthetic:
                latents = latents_or_images
            else:
                with torch.no_grad():
                    noise_for_vae = torch.randn_like(latents_or_images[:, :m_config.latent_channels])
                    noise_for_vae = torch.randn(
                        latents_or_images.shape[0], m_config.latent_channels,
                        m_config.latent_size, m_config.latent_size,
                        device=device,
                    )
                    latents = vae(latents_or_images, noise_for_vae)

            with torch.no_grad():
                text_embeddings = clip_model(tokens)

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, s_config.num_train_timesteps, (latents.shape[0],),
                device=device,
            ).long()

            noisy_latents = scheduler.add_noise(latents, noise, timesteps)
            time_emb = get_time_embedding(timesteps)

            with autocast(enabled=t_config.mixed_precision):
                noise_pred = unet(noisy_latents, text_embeddings, time_emb)
                loss = F.mse_loss(noise_pred, noise)
                loss = loss / t_config.gradient_accumulation_steps

            scaler.scale(loss).backward()

            if (batch_idx + 1) % t_config.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(unet.parameters(), t_config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                lr_scheduler.step()
                ema.update(unet)
                global_step += 1

            current_loss = loss.item() * t_config.gradient_accumulation_steps
            epoch_loss += current_loss
            num_batches += 1
            loss_history.append(current_loss)

            progress.set_postfix({
                "loss": f"{current_loss:.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
                "step": global_step,
            })

            if global_step > 0 and global_step % t_config.save_every == 0:
                save_path = os.path.join(args.output_dir, f"checkpoint_step_{global_step}.pt")
                torch.save({
                    "step": global_step,
                    "epoch": epoch,
                    "model_state_dict": unet.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": current_loss,
                    "ema_shadow": ema.shadow,
                }, save_path)
                print(f"\nSaved checkpoint to {save_path}")

        avg_loss = epoch_loss / max(num_batches, 1)
        print(f"Epoch {epoch + 1} complete | Average loss: {avg_loss:.4f}")

        epoch_save_path = os.path.join(args.output_dir, f"checkpoint_epoch_{epoch + 1}.pt")
        torch.save({
            "step": global_step,
            "epoch": epoch,
            "model_state_dict": unet.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": avg_loss,
            "ema_shadow": ema.shadow,
        }, epoch_save_path)

    final_path = os.path.join(args.output_dir, "final_model.pt")
    ema.apply(unet)
    torch.save({"model_state_dict": unet.state_dict()}, final_path)
    print(f"Training complete. Final model saved to {final_path}")

    loss_log_path = os.path.join(args.output_dir, "loss_log.txt")
    with open(loss_log_path, "w") as f:
        for i, l in enumerate(loss_history):
            f.write(f"{i},{l:.6f}\n")

    return loss_history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Stable Diffusion UNet")
    parser.add_argument("--image_dir", type=str, default="./data/images")
    parser.add_argument("--metadata_csv", type=str, default="./data/metadata.csv")
    parser.add_argument("--vocab_path", type=str, default="./data/vocab.json")
    parser.add_argument("--merges_path", type=str, default="./data/merges.txt")
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--pretrained_ckpt", type=str, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--dataset_size", type=int, default=10000)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--use_synthetic", action="store_true")
    args = parser.parse_args()
    train(args)
