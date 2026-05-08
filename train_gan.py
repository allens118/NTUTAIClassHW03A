import argparse
import json
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, utils


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".npy", ".npz"}


class WaferDataset(Dataset):
    def __init__(self, data_dir: Path, img_size: int):
        self.paths = [
            p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        if not self.paths:
            raise FileNotFoundError(f"No image files found in {data_dir}")
        self.file_paths = [p for p in self.paths if p.suffix.lower() != ".npz"]

        self.npz_arrays = []
        self.npz_sizes = []
        for p in self.paths:
            if p.suffix.lower() == ".npz":
                z = np.load(p, mmap_mode="r")
                if "arr_0" not in z.files:
                    continue
                arr0 = z["arr_0"]
                if arr0.ndim != 3:
                    continue
                self.npz_arrays.append(arr0)
                self.npz_sizes.append(int(arr0.shape[0]))

        self.file_count = len(self.file_paths)
        self.npz_count = int(sum(self.npz_sizes))
        self.total_count = self.file_count + self.npz_count

        self.transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )

    def __len__(self) -> int:
        return self.total_count

    def _read_image(self, path: Path) -> Image.Image:
        if path.suffix.lower() == ".npy":
            arr = np.load(path)
            arr = np.squeeze(arr)
            if arr.ndim != 2:
                raise ValueError(f"Unsupported npy shape {arr.shape} at {path}")
            arr = arr.astype(np.float32)
            arr -= arr.min()
            if arr.max() > 0:
                arr /= arr.max()
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
            return Image.fromarray(arr, mode="L")

        img = Image.open(path).convert("L")
        return img

    def __getitem__(self, idx: int):
        if idx < self.file_count:
            img = self._read_image(self.file_paths[idx])
        else:
            i = idx - self.file_count
            source = 0
            while i >= self.npz_sizes[source]:
                i -= self.npz_sizes[source]
                source += 1
            arr = np.array(self.npz_arrays[source][i], dtype=np.float32)
            arr -= arr.min()
            if arr.max() > 0:
                arr /= arr.max()
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
            img = Image.fromarray(arr, mode="L")
        x = self.transform(img)
        return x, 0


class Generator(nn.Module):
    def __init__(self, latent_dim: int, channels: int = 1, base: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, base * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(base * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(base * 8, base * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(True),
            nn.ConvTranspose2d(base, channels, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, channels: int = 1, base: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, base, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base, base * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 4, base * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)


def init_weights(module: nn.Module):
    classname = module.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0)


def denorm(x: torch.Tensor) -> torch.Tensor:
    return (x * 0.5 + 0.5).clamp(0, 1)


def mse_to_nearest_real(fake: torch.Tensor, real_pool: torch.Tensor) -> float:
    fake_flat = fake.view(fake.size(0), -1).cpu().numpy()
    real_flat = real_pool.view(real_pool.size(0), -1).cpu().numpy()
    values = []
    for f in fake_flat:
        d = np.mean((real_flat - f[None, :]) ** 2, axis=1)
        values.append(float(np.min(d)))
    return float(np.mean(values))


def plot_losses(g_losses: List[float], d_losses: List[float], out_path: Path):
    plt.figure(figsize=(8, 5))
    plt.plot(g_losses, label="Generator Loss")
    plt.plot(d_losses, label="Discriminator Loss")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("GAN Training Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    dataset = WaferDataset(data_dir, args.img_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )

    net_g = Generator(args.latent_dim, channels=1, base=args.base_channels).to(device)
    net_d = Discriminator(channels=1, base=args.base_channels).to(device)
    net_g.apply(init_weights)
    net_d.apply(init_weights)

    criterion = nn.BCELoss()
    opt_g = torch.optim.Adam(net_g.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    opt_d = torch.optim.Adam(net_d.parameters(), lr=args.lr, betas=(args.beta1, 0.999))

    g_losses: List[float] = []
    d_losses: List[float] = []

    fixed_noise = torch.randn(64, args.latent_dim, 1, 1, device=device)

    for epoch in range(args.epochs):
        for real, _ in loader:
            real = real.to(device)
            bsz = real.size(0)

            real_label = torch.full((bsz,), 1.0, device=device)
            fake_label = torch.full((bsz,), 0.0, device=device)

            # Train Discriminator
            net_d.zero_grad(set_to_none=True)
            out_real = net_d(real)
            loss_d_real = criterion(out_real, real_label)

            noise = torch.randn(bsz, args.latent_dim, 1, 1, device=device)
            fake = net_g(noise)
            out_fake = net_d(fake.detach())
            loss_d_fake = criterion(out_fake, fake_label)

            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            opt_d.step()

            # Train Generator
            net_g.zero_grad(set_to_none=True)
            out_fake_g = net_d(fake)
            loss_g = criterion(out_fake_g, real_label)
            loss_g.backward()
            opt_g.step()

            g_losses.append(float(loss_g.item()))
            d_losses.append(float(loss_d.item()))

        print(f"Epoch [{epoch+1}/{args.epochs}] D: {loss_d.item():.4f} G: {loss_g.item():.4f}")

    with torch.no_grad():
        fake_eval = net_g(fixed_noise).cpu()

    real_samples = next(iter(loader))[0][:64].cpu()

    fake_show = denorm(fake_eval)
    real_show = denorm(real_samples)

    utils.save_image(fake_show, out_dir / "generated_grid.png", nrow=8)
    utils.save_image(real_show, out_dir / "real_grid.png", nrow=8)
    plot_losses(g_losses, d_losses, out_dir / "loss_curve.png")

    mse_val = mse_to_nearest_real(fake_show, real_show)

    metrics = {
        "mse_to_nearest_real": mse_val,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "latent_dim": args.latent_dim,
        "img_size": args.img_size,
        "num_samples": len(dataset),
        "device": str(device),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    torch.save(
        {
            "generator": net_g.state_dict(),
            "discriminator": net_d.state_dict(),
            "args": vars(args),
            "metrics": metrics,
        },
        out_dir / "checkpoint_last.pt",
    )

    print("Training complete.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HW3_A MixedWM38 GAN training")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--img_size", type=int, default=64)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")

    train(parser.parse_args())

