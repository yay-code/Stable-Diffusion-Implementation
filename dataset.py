import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import csv


class text_image_dataset(Dataset):

    def __init__(self, image_dir, metadata_csv, tokenizer_instance, image_size=512, max_seq_len=77):
        self.image_dir = image_dir
        self.tokenizer_instance = tokenizer_instance
        self.max_seq_len = max_seq_len

        self.image_transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

        self.samples = []
        with open(metadata_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_path = os.path.join(image_dir, row["filename"])
                caption = row["caption"]
                if os.path.exists(image_path):
                    self.samples.append((image_path, caption))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, caption = self.samples[idx]

        image = Image.open(image_path).convert("RGB")
        image = self.image_transform(image)

        tokens = self.tokenizer_instance.encode(caption, max_length=self.max_seq_len)
        tokens = torch.tensor(tokens, dtype=torch.long)

        return image, tokens


class synthetic_dataset(Dataset):

    def __init__(self, num_samples=1000, image_size=512, latent_channels=4, latent_size=64, max_seq_len=77):
        self.num_samples = num_samples
        self.image_size = image_size
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.max_seq_len = max_seq_len

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        generator = torch.Generator().manual_seed(idx)
        latent = torch.randn(self.latent_channels, self.latent_size, self.latent_size, generator=generator)
        tokens = torch.randint(0, 49408, (self.max_seq_len,), generator=generator)
        return latent, tokens
