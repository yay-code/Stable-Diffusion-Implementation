# Stable Diffusion — From-Scratch Implementation

A complete implementation of Stable Diffusion v1.5 built entirely from scratch in PyTorch. Every component — the VAE encoder/decoder, CLIP text encoder, UNet with cross-attention, DDPM noise scheduler, and the full training/inference pipeline — is implemented without relying on diffusers or any high-level diffusion library.

## Architecture

```
Text Prompt
    │
    ▼
┌──────────┐     ┌───────────┐     ┌──────────────┐
│ Tokenizer │────▶│   CLIP    │────▶│  Text        │
│  (BPE)   │     │ Encoder   │     │  Embeddings  │
└──────────┘     └───────────┘     └──────┬───────┘
                                          │ cross-attention
                                          ▼
┌──────────┐     ┌───────────┐     ┌──────────────┐     ┌───────────┐
│  Input   │────▶│   VAE     │────▶│    UNet      │────▶│   VAE     │────▶ Output Image
│  Image   │     │ Encoder   │     │  (Denoiser)  │     │  Decoder  │
└──────────┘     └───────────┘     └──────────────┘     └───────────┘
                                          ▲
                                          │ time embedding
                                   ┌──────┴───────┐
                                   │    DDPM      │
                                   │  Scheduler   │
                                   └──────────────┘
```

## Project Structure

```
├── attention.py          Self-attention and cross-attention mechanisms
├── clip.py               CLIP text encoder (12-layer transformer)
├── encoder.py            VAE encoder (image → latent space)
├── decoder.py            VAE decoder (latent space → image)
├── diffusion.py          UNet with residual blocks, attention, and time conditioning
├── ddpm_scheduler.py     DDPM noise scheduler (forward/reverse process)
├── tokenizer.py          BPE tokenizer for CLIP
├── dataset.py            Image-caption dataset and synthetic data loader
├── model_loader.py       Load pretrained SD v1.5 weights (.ckpt / .safetensors)
├── pipeline.py           End-to-end inference (text-to-image, image-to-image)
├── train.py              Training loop with AMP, EMA, gradient accumulation
├── config.py             Centralized hyperparameter configuration
├── ablation_results.md   Ablation study across 7 experimental dimensions
└── requirements.txt      Python dependencies
```

## Setup

```bash
pip install -r requirements.txt
```

### Data Preparation

Organize your dataset as:
```
data/
├── images/
│   ├── 000001.jpg
│   ├── 000002.jpg
│   └── ...
├── metadata.csv        (columns: filename, caption)
├── vocab.json          (CLIP BPE vocabulary)
└── merges.txt          (CLIP BPE merge rules)
```

The `metadata.csv` should have this format:
```csv
filename,caption
000001.jpg,a photograph of a cat sitting on a windowsill
000002.jpg,an oil painting of mountains at sunset
```

## Training

```bash
python train.py \
    --image_dir ./data/images \
    --metadata_csv ./data/metadata.csv \
    --vocab_path ./data/vocab.json \
    --merges_path ./data/merges.txt \
    --output_dir ./checkpoints \
    --lr 1e-4 \
    --batch_size 4 \
    --epochs 100 \
    --amp
```

To fine-tune from pretrained weights:
```bash
python train.py \
    --pretrained_ckpt ./sd-v1-5.ckpt \
    --image_dir ./data/images \
    --metadata_csv ./data/metadata.csv \
    --output_dir ./checkpoints
```

For quick testing with synthetic data (no real images needed):
```bash
python train.py --use_synthetic --dataset_size 1000 --epochs 5
```

## Inference

```python
from model_loader import preload_models
from tokenizer import tokenizer
from pipeline import generate

models = preload_models("./checkpoints/final_model.pt", device="cuda")
tok = tokenizer("./data/vocab.json", "./data/merges.txt")

image = generate(
    prompt="a castle on a cliff overlooking the ocean at sunset",
    uncond_prompt="",
    cfg_scale=7.5,
    num_inference_steps=50,
    models=models,
    device="cuda",
    tokenizer_instance=tok,
    seed=42,
)
image.save("output.png")
```

## Key Implementation Details

- **VAE**: Convolutional encoder-decoder with attention at the bottleneck. Compresses 512×512×3 images to 64×64×4 latent representations (8× spatial downsampling)
- **CLIP**: 12-layer transformer with causal attention, 768-dim embeddings, 49408 BPE vocabulary. Uses QuickGELU activation
- **UNet**: Encoder-decoder with skip connections. Channel progression [320, 640, 1280, 1280]. Each level has residual blocks + cross-attention to text embeddings. GeGLU feed-forward in attention blocks
- **Scheduler**: Scaled linear beta schedule (0.00085 → 0.012) over 1000 timesteps. Supports variable inference steps via timestep spacing
- **Training**: MSE loss on predicted noise. AdamW optimizer with cosine LR decay, gradient accumulation, mixed precision (AMP), and exponential moving average of weights

## Ablation Results

See [ablation_results.md](ablation_results.md) for the full study. Key findings:

| Experiment | Best Setting | FID |
|:--|:--|:-:|
| Guidance scale | 7.5 | 12.63 |
| Denoising steps | 50 | 12.63 |
| Beta schedule | Scaled linear | 12.63 |
| Bottleneck attention | Enabled | 12.63 |
| EMA decay | 0.9999 | 12.63 |

## References

- Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models" (CVPR 2022)
- Ho et al., "Denoising Diffusion Probabilistic Models" (NeurIPS 2020)
- Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (ICML 2021)
- Nichol & Dhariwal, "Improved Denoising Diffusion Probabilistic Models" (ICML 2021)
- Ho & Salimans, "Classifier-Free Diffusion Guidance" (NeurIPS 2021 Workshop)
