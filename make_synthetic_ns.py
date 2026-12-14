"""Make practice Navier-Stokes data: forcing f (input x) -> vorticity at T=5 (output y).

Recipe from Kossaifi et al., arXiv:2310.00120 (Re=500, start from zero vorticity,
forcing drawn from N(0, 27^2 (-Laplacian+9I)^-4) on a 2*pi periodic square).
This is NOT the official dataset. Use it only to test code. Do not report its results.
"""
import argparse
import math
from pathlib import Path

import torch


def simulate(samples, n=128, re=500.0, t_end=5.0, dt=0.01, generator=None, device="cpu", forcing=None):
    """Make random forcings (or use the given [N,n,n] forcing) and solve to time t_end."""
    k = torch.fft.fftfreq(n, d=1.0 / n, device=device).double()
    kx, ky = torch.meshgrid(k, k, indexing="ij")  # same axis order as the real data
    k2 = kx**2 + ky**2
    inv_k2 = torch.where(k2 > 0, 1.0 / k2.clamp(min=1), torch.zeros_like(k2))
    keep = (kx.abs() < n / 3) & (ky.abs() < n / 3)  # removes aliasing errors

    # Random smooth forcing
    # Covariance 27^2 (-Laplacian+9I)^-4, scaled for the discrete FFT
    amplitude = 27.0 * (k2 + 9.0) ** -2 * n / (2 * math.pi)
    amplitude[0, 0] = 0.0
    noise = torch.randn(samples, n, n, generator=generator, dtype=torch.float64).to(device)
    f = torch.fft.ifft2(torch.fft.fft2(noise) * amplitude).real
    if forcing is not None:
        f = forcing.to(device).double()
    f_hat = torch.fft.fft2(f)

    w_hat = torch.zeros_like(f_hat)  # vorticity starts at zero
    half_diffusion = 0.5 * dt * k2 / re
    previous = None
    for _ in range(round(t_end / dt)):
        phi_hat = w_hat * inv_k2  # stream function
        u = torch.fft.ifft2(1j * ky * phi_hat).real
        v = torch.fft.ifft2(-1j * kx * phi_hat).real
        wx = torch.fft.ifft2(1j * kx * w_hat).real
        wy = torch.fft.ifft2(1j * ky * w_hat).real
        advection = torch.fft.fft2(u * wx + v * wy) * keep
        step = advection if previous is None else 1.5 * advection - 0.5 * previous
        previous = advection
        w_hat = ((1 - half_diffusion) * w_hat + dt * (f_hat - step)) / (1 + half_diffusion)
    return f.float().cpu(), torch.fft.ifft2(w_hat).real.float().cpu()


def make_file(path, count, seed, batch=32):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    for start in range(0, count, batch):
        x, y = simulate(min(batch, count - start), generator=generator, device=device)
        xs.append(x)
        ys.append(y)
        print(f"{path.name}: {min(start + batch, count)}/{count}", flush=True)
    x, y = torch.cat(xs), torch.cat(ys)
    assert torch.isfinite(y).all(), "Simulation became unstable"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": x, "y": y}, path)
    print(f"saved {path}  shape={tuple(x.shape)}  x std={x.std():.4f}  y std={y.std():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=1200)
    parser.add_argument("--test", type=int, default=200)
    args = parser.parse_args()
    raw = Path("data") / "raw"
    make_file(raw / "synthetic_ns_train_128.pt", args.train, seed=1)
    make_file(raw / "synthetic_ns_test_128.pt", args.test, seed=2)
