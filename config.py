from dataclasses import dataclass


@dataclass
class model_config:
    image_size: int = 512
    latent_channels: int = 4
    latent_size: int = 64
    n_vocab: int = 49408
    max_seq_len: int = 77
    clip_embed_dim: int = 768
    clip_n_heads: int = 12
    clip_n_layers: int = 12
    unet_channels: list = None
    unet_attention_heads: int = 8
    vae_scaling_factor: float = 0.18215

    def __post_init__(self):
        if self.unet_channels is None:
            self.unet_channels = [320, 640, 1280, 1280]


@dataclass
class train_config:
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    batch_size: int = 4
    num_epochs: int = 100
    warmup_steps: int = 1000
    gradient_accumulation_steps: int = 4
    mixed_precision: bool = True
    save_every: int = 5000
    log_every: int = 100
    max_grad_norm: float = 1.0
    ema_decay: float = 0.9999
    num_workers: int = 4


@dataclass
class scheduler_config:
    num_train_timesteps: int = 1000
    beta_start: float = 0.00085
    beta_end: float = 0.012
    beta_schedule: str = "scaled_linear"
    clip_sample: bool = False
    prediction_type: str = "epsilon"


@dataclass
class inference_config:
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    height: int = 512
    width: int = 512
    seed: int = 42
