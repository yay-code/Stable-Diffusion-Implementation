import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from ddpm_scheduler import ddpm_scheduler


def generate(
    prompt,
    uncond_prompt="",
    input_image=None,
    strength=0.8,
    do_cfg=True,
    cfg_scale=7.5,
    num_inference_steps=50,
    models=None,
    seed=42,
    device="cpu",
    tokenizer_instance=None,
):
    generator = torch.Generator(device=device)
    if seed is not None:
        generator.manual_seed(seed)

    clip_model = models["clip"]
    encoder = models["encoder"]
    decoder = models["decoder"]
    diffusion_model = models["diffusion"]

    clip_model.eval()
    encoder.eval()
    decoder.eval()
    diffusion_model.eval()

    scheduler = ddpm_scheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
    )
    scheduler.set_inference_timesteps(num_inference_steps)

    with torch.no_grad():
        cond_tokens = torch.tensor([tokenizer_instance.encode(prompt)], dtype=torch.long, device=device)
        cond_context = clip_model(cond_tokens)

        if do_cfg:
            uncond_tokens = torch.tensor([tokenizer_instance.encode(uncond_prompt)], dtype=torch.long, device=device)
            uncond_context = clip_model(uncond_tokens)
            context = torch.cat([cond_context, uncond_context])
        else:
            context = cond_context

        latent_shape = (1, 4, 64, 64)

        if input_image is not None:
            input_image_tensor = _preprocess_image(input_image, device)
            encoder_noise = torch.randn(latent_shape, generator=generator, device=device)
            latents = encoder(input_image_tensor, encoder_noise)

            num_start = int(num_inference_steps * strength)
            scheduler.set_inference_timesteps(num_inference_steps)
            start_timestep = scheduler.timesteps[num_inference_steps - num_start]
            noise = torch.randn(latents.shape, generator=generator, device=device)
            latents = scheduler.add_noise(latents, noise, torch.tensor([start_timestep]))
            timesteps = scheduler.timesteps[num_inference_steps - num_start:]
        else:
            latents = torch.randn(latent_shape, generator=generator, device=device)
            timesteps = scheduler.timesteps

        for i, t in enumerate(tqdm(timesteps, desc="Sampling")):
            time_tensor = torch.tensor([t], dtype=torch.long, device=device)

            latent_input = latents
            if do_cfg:
                latent_input = torch.cat([latents, latents])

            noise_pred = diffusion_model(latent_input, context, time_tensor)

            if do_cfg:
                noise_pred_cond, noise_pred_uncond = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + cfg_scale * (noise_pred_cond - noise_pred_uncond)

            latents = scheduler.step(noise_pred, t.item(), latents, generator=generator)

        decoded = decoder(latents)

    image = _postprocess_image(decoded)
    return image


def _preprocess_image(image, device):
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    if isinstance(image, Image.Image):
        image = image.resize((512, 512))
        image = np.array(image).astype(np.float32) / 255.0
        image = 2.0 * image - 1.0
        image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    return image.to(device)


def _postprocess_image(decoded):
    decoded = decoded.squeeze(0)
    decoded = (decoded + 1.0) / 2.0
    decoded = decoded.clamp(0, 1)
    decoded = decoded.permute(1, 2, 0)
    decoded = (decoded.cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(decoded)
