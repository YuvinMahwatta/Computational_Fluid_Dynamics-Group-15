"""Compare the real Navier-Stokes data with the synthetic data. Run from the project folder."""
from pathlib import Path

import torch

from make_synthetic_ns import simulate

RAW = Path("data") / "raw"


def load(name):
    data = torch.load(RAW / name, map_location="cpu", weights_only=True, mmap=True)
    print(f"\n{name}: keys={list(data)}")
    for key, value in data.items():
        if torch.is_tensor(value):
            print(f"  {key}: shape={tuple(value.shape)} dtype={value.dtype}")
    return data


def describe(label, field):
    field = field.double()
    power = torch.fft.fft2(field).abs().square().mean(0)
    k = torch.fft.fftfreq(field.shape[-1], d=1.0 / field.shape[-1])
    radius = torch.sqrt(k[None, :] ** 2 + k[:, None] ** 2)
    total = power.sum()
    bands = [float(power[(radius >= a) & (radius < b)].sum() / total) for a, b in ((0, 4), (4, 8), (8, 999))]
    print(f"  {label:<12} mean={field.mean():+.4f} std={field.std():.4f} "
          f"min={field.min():+.4f} max={field.max():+.4f} "
          f"large/medium/small shapes={bands[0]:.2f}/{bands[1]:.2f}/{bands[2]:.2f}")


real = load("nsforcing_train_128.pt")
fake = load("synthetic_ns_train_128.pt")
for key, title in (("x", "Input x (force)"), ("y", "Output y (vorticity)")):
    print(f"\n{title}")
    describe("real", real[key][:200].reshape(-1, 128, 128))
    describe("synthetic", fake[key][:200].reshape(-1, 128, 128))

# Strongest check: solve the REAL forcing with our code and compare with the REAL answer.
x = real["x"][:4].reshape(-1, 128, 128).float()
y = real["y"][:4].reshape(-1, 128, 128).float()
_, ours = simulate(len(x), forcing=x)
error = torch.linalg.norm((ours - y).flatten(1), dim=1) / torch.linalg.norm(y.flatten(1), dim=1)
print("\nOur solver vs real answer, relative L2 per sample:", [round(e, 3) for e in error.tolist()])
