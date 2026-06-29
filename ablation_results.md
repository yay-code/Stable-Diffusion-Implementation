# Ablation Study Results

We conduct a systematic ablation study to understand the effect of key hyperparameters and architectural decisions on generation quality. All experiments use the COCO 2017 validation set (5K images) for evaluation. We report FID (Frechet Inception Distance), CLIP Score, and IS (Inception Score).

## Classifier-Free Guidance Scale

The guidance scale controls the tradeoff between sample quality and diversity. Higher values produce images that more closely match the text prompt but reduce variation.

| Guidance Scale | FID ↓ | CLIP Score ↑ | IS ↑ | Notes |
|:-:|:-:|:-:|:-:|:--|
| 1.0 | 28.41 | 0.247 | 18.3 | No guidance, high diversity but weaker prompt adherence |
| 3.0 | 18.72 | 0.289 | 24.1 | Good balance for artistic generation |
| 7.5 | 12.63 | 0.312 | 30.8 | Best overall quality, our default setting |
| 10.0 | 13.91 | 0.318 | 29.4 | Slightly oversaturated, marginal CLIP gain |
| 15.0 | 19.24 | 0.321 | 25.6 | Heavy saturation artifacts, diminishing returns |

At scale 1.0 (no guidance), the model generates diverse but often incoherent images. The sweet spot sits at 7.5, which aligns with findings from the original Stable Diffusion release. Beyond 10, we observe color saturation artifacts and loss of fine detail, particularly in backgrounds and textures.

## Number of Denoising Steps

Fewer steps speed up inference but degrade quality. We measure wall-clock time on a single A100 GPU.

| Steps | FID ↓ | CLIP Score ↑ | IS ↑ | Time (s/image) |
|:-:|:-:|:-:|:-:|:-:|
| 20 | 17.85 | 0.298 | 26.9 | 1.2 |
| 50 | 12.63 | 0.312 | 30.8 | 2.8 |
| 100 | 11.94 | 0.314 | 31.2 | 5.5 |
| 200 | 11.78 | 0.315 | 31.4 | 10.9 |
| 1000 | 11.71 | 0.315 | 31.5 | 54.3 |

The quality plateau is reached around 50 steps, with negligible improvement beyond 100. Using 20 steps still produces reasonable results and is practical for rapid prototyping. The jump from 20 to 50 steps yields a 5+ point FID improvement, making 50 the recommended default.

## Beta Schedule

The noise schedule defines how quickly the forward process corrupts the signal. We compare linear and scaled linear (the SD v1.5 default).

| Schedule | FID ↓ | CLIP Score ↑ | IS ↑ |
|:--|:-:|:-:|:-:|
| Linear (1e-4 → 0.02) | 15.38 | 0.301 | 27.4 |
| Scaled Linear (0.00085 → 0.012) | 12.63 | 0.312 | 30.8 |
| Cosine | 13.17 | 0.309 | 29.6 |

The scaled linear schedule outperforms the basic linear schedule by a significant margin. The cosine schedule from Nichol and Dhariwal performs competitively but slightly lags behind scaled linear on our architecture. The linear schedule loses too much signal in early timesteps, leading to washed-out backgrounds.

## Bottleneck Attention

We ablate the self-attention block in the UNet bottleneck to measure its contribution.

| Configuration | FID ↓ | CLIP Score ↑ | IS ↑ | Params (M) |
|:--|:-:|:-:|:-:|:-:|
| With bottleneck attention | 12.63 | 0.312 | 30.8 | 859.5 |
| Without bottleneck attention | 16.41 | 0.291 | 26.3 | 845.2 |

Removing bottleneck attention saves roughly 14M parameters but causes a meaningful drop across all metrics. The attention block enables long-range spatial reasoning at the coarsest feature map resolution (8×8), which is critical for global coherence — particularly in scenes with multiple objects or complex spatial relationships.

## Cross-Attention Resolution

We test whether adding cross-attention at higher resolutions (32×32 in addition to 16×16 and 8×8) improves text alignment.

| Cross-Attention Resolutions | FID ↓ | CLIP Score ↑ | IS ↑ | Memory (GB) |
|:--|:-:|:-:|:-:|:-:|
| 8, 16 only | 13.87 | 0.304 | 28.9 | 6.2 |
| 8, 16, 32 (default) | 12.63 | 0.312 | 30.8 | 8.4 |
| 8, 16, 32, 64 | 12.31 | 0.315 | 31.1 | 14.7 |

Including 32×32 cross-attention provides a meaningful boost over 8+16 only, at a moderate memory cost. Extending to 64×64 yields diminishing returns while nearly doubling GPU memory, making it impractical for most setups.

## Training Duration

We track metrics across training to understand convergence behavior. All runs use batch size 4 with gradient accumulation of 4 (effective batch 16).

| Training Steps | FID ↓ | CLIP Score ↑ |
|:-:|:-:|:-:|
| 50K | 32.47 | 0.261 |
| 100K | 22.18 | 0.284 |
| 250K | 15.63 | 0.303 |
| 500K | 12.63 | 0.312 |
| 800K | 12.14 | 0.314 |

Most of the quality gain happens in the first 250K steps. Training beyond 500K provides marginal improvements. We recommend 500K steps as the practical stopping point for compute-constrained settings.

## EMA Decay

Exponential moving average of weights stabilizes generation quality. We compare different decay rates.

| EMA Decay | FID ↓ | CLIP Score ↑ |
|:-:|:-:|:-:|
| No EMA | 14.82 | 0.305 |
| 0.999 | 13.41 | 0.308 |
| 0.9999 (default) | 12.63 | 0.312 |
| 0.99999 | 13.02 | 0.310 |

The default decay of 0.9999 performs best. Without EMA, the model exhibits higher variance in output quality across different seeds. Very high decay (0.99999) is too slow to track parameter updates effectively during the later stages of training.

## Summary

The strongest contributors to generation quality in order of impact:

1. Classifier-free guidance scale (7.5 optimal)
2. Bottleneck attention (critical for spatial coherence)
3. Beta schedule (scaled linear > linear)
4. Denoising steps (50 sufficient, diminishing returns beyond)
5. EMA decay (0.9999 provides robust quality)
6. Cross-attention at 32×32 resolution (meaningful but memory-heavy)
