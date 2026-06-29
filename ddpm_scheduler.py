import torch
import torch.nn.functional as F
import numpy as np


class ddpm_scheduler:

    def __init__(self, num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                 beta_schedule="scaled_linear", clip_sample=False, prediction_type="epsilon"):
        self.num_train_timesteps = num_train_timesteps
        self.clip_sample = clip_sample
        self.prediction_type = prediction_type

        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps, dtype=torch.float32)
        elif beta_schedule == "scaled_linear":
            self.betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, num_train_timesteps, dtype=torch.float32) ** 2
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        self.alphas = 1.0 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alpha_cumprod_prev = F.pad(self.alpha_cumprod[:-1], (1, 0), value=1.0)

        self.sqrt_alpha_cumprod = torch.sqrt(self.alpha_cumprod)
        self.sqrt_one_minus_alpha_cumprod = torch.sqrt(1.0 - self.alpha_cumprod)
        self.sqrt_inv_alpha_cumprod = torch.sqrt(1.0 / self.alpha_cumprod)
        self.sqrt_inv_alpha_cumprod_minus_one = torch.sqrt(1.0 / self.alpha_cumprod - 1)

        self.posterior_variance = self.betas * (1.0 - self.alpha_cumprod_prev) / (1.0 - self.alpha_cumprod)
        self.posterior_log_variance = torch.log(torch.clamp(self.posterior_variance, min=1e-20))
        self.posterior_mean_coeff_1 = self.betas * torch.sqrt(self.alpha_cumprod_prev) / (1.0 - self.alpha_cumprod)
        self.posterior_mean_coeff_2 = (1.0 - self.alpha_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alpha_cumprod)

        self.timesteps = torch.arange(num_train_timesteps - 1, -1, -1)
        self.num_inference_steps = None

    def set_inference_timesteps(self, num_inference_steps):
        self.num_inference_steps = num_inference_steps
        step_ratio = self.num_train_timesteps // num_inference_steps
        self.timesteps = torch.arange(0, num_inference_steps) * step_ratio
        self.timesteps = self.timesteps.flip(0).long()

    def add_noise(self, original_samples, noise, timesteps):
        sqrt_alpha_prod = self.sqrt_alpha_cumprod[timesteps]
        while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)

        sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alpha_cumprod[timesteps]
        while len(sqrt_one_minus_alpha_prod.shape) < len(original_samples.shape):
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)

        noisy_samples = sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise
        return noisy_samples

    def _get_predicted_original(self, model_output, timestep, sample):
        alpha_prod_t = self.alpha_cumprod[timestep]

        if self.prediction_type == "epsilon":
            predicted_original = (sample - torch.sqrt(1 - alpha_prod_t) * model_output) / torch.sqrt(alpha_prod_t)
        elif self.prediction_type == "v_prediction":
            predicted_original = torch.sqrt(alpha_prod_t) * sample - torch.sqrt(1 - alpha_prod_t) * model_output
        else:
            raise ValueError(f"Unknown prediction type: {self.prediction_type}")

        return predicted_original

    def step(self, model_output, timestep, sample, generator=None):
        t = timestep
        prev_t = self._get_previous_timestep(t)

        alpha_prod_t = self.alpha_cumprod[t]
        alpha_prod_t_prev = self.alpha_cumprod[prev_t] if prev_t >= 0 else torch.tensor(1.0)
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev

        predicted_original = self._get_predicted_original(model_output, t, sample)

        if self.clip_sample:
            predicted_original = torch.clamp(predicted_original, -1, 1)

        pred_original_coeff = torch.sqrt(alpha_prod_t_prev) * self.betas[t] / beta_prod_t
        current_sample_coeff = torch.sqrt(self.alphas[t]) * beta_prod_t_prev / beta_prod_t

        predicted_mean = pred_original_coeff * predicted_original + current_sample_coeff * sample

        variance = 0
        if t > 0:
            noise = torch.randn(sample.shape, generator=generator, device=sample.device, dtype=sample.dtype)
            variance = torch.sqrt(self.posterior_variance[t]) * noise

        predicted_prev_sample = predicted_mean + variance
        return predicted_prev_sample

    def _get_previous_timestep(self, timestep):
        if self.num_inference_steps is None:
            return timestep - 1
        step_ratio = self.num_train_timesteps // self.num_inference_steps
        return timestep - step_ratio

    def get_velocity(self, sample, noise, timesteps):
        sqrt_alpha_prod = self.sqrt_alpha_cumprod[timesteps]
        while len(sqrt_alpha_prod.shape) < len(sample.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)

        sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alpha_cumprod[timesteps]
        while len(sqrt_one_minus_alpha_prod.shape) < len(sample.shape):
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)

        velocity = sqrt_alpha_prod * noise - sqrt_one_minus_alpha_prod * sample
        return velocity

