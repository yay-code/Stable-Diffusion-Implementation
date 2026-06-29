import torch
from torch import nn
from torch.nn import functional as F
from decoder import vae_attention_block, vae_residual_block


class vae_encoder(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            vae_residual_block(128, 128),
            vae_residual_block(128, 128),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=0),
            vae_residual_block(128, 256),
            vae_residual_block(256, 256),

            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=0),
            vae_residual_block(256, 512),
            vae_residual_block(512, 512),
            vae_residual_block(512, 512),

            nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=0),
            vae_residual_block(512, 512),
            vae_residual_block(512, 512),
            vae_residual_block(512, 512),

            vae_attention_block(512),

            vae_residual_block(512, 512),
            nn.GroupNorm(32, 512),
            nn.SiLU(),
            nn.Conv2d(512, 8, kernel_size=3, padding=1),
            nn.Conv2d(8, 8, kernel_size=1, padding=0)
        )

    def forward(self, x: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        for module in self:
            if getattr(module, 'stride', None) == (2, 2):
                x = F.pad(x, (0, 1, 0, 1))
            x = module(x)

        mean, log_variance = torch.chunk(x, 2, dim=1)
        log_variance = torch.clamp(log_variance, -30, 20)
        variance = log_variance.exp()
        std_deviation = variance.sqrt()

        x = mean + std_deviation * noise
        x *= 0.18215

        return x
