#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import h5py
import pandas as pd
import matplotlib.pyplot as plt


def sorted_fields(field_dir, suffix):
    return sorted(field_dir.glob(f"*_{suffix}.h5"))


def read_dataset(path):
    with h5py.File(path, "r") as f:
        key = list(f.keys())[0]
        return np.array(f[key])


def central_grad(f, dx, dy):
    dfdx = np.gradient(f, dx, axis=0)
    dfdy = np.gradient(f, dy, axis=1)
    return dfdx, dfdy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputdir", default="outputdir")
    ap.add_argument("--core-radius", type=float, default=0.06)
    ap.add_argument("--rho-threshold", type=float, default=0.5)
    args = ap.parse_args()

    out = Path(args.outputdir)
    fields = out / "fields"
    phi_files = sorted_fields(fields, "phi")
    temp_files = sorted_fields(fields, "temp")
    if not phi_files or not temp_files:
        raise FileNotFoundError("No *_phi.h5 or *_temp.h5 files found in outputdir/fields")

    with h5py.File(out / "cordin_info.h5", "r") as f:
        x = np.array(f["x"])
        y = np.array(f["y"])

    X, Y = np.meshgrid(x, y, indexing="ij")
    xc, yc = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
    TH = np.arctan2(Y - yc, X - xc)
    dx = np.mean(np.diff(x))
    dy = np.mean(np.diff(y))

    rows = []
    for n, (pf, tf) in enumerate(zip(phi_files, temp_files)):
        phi = read_dataset(pf).squeeze()
        temp = read_dataset(tf).squeeze()

        ice = (phi >= args.rho_threshold).astype(float)
        area = ice.sum() * dx * dy

        weight = ice / max(ice.sum(), 1.0)
        eps2 = np.sum(weight * np.cos(2 * TH))

        dtdx, dtdy = central_grad(temp, dx, dy)
        dphidx, dphidy = central_grad(phi, dx, dy)
        gphi = np.sqrt(dphidx**2 + dphidy**2) + 1e-12
        nx, ny = dphidx / gphi, dphidy / gphi
        qn = -(dtdx * nx + dtdy * ny)

        iface = np.abs(phi - 0.5) <= 0.02
        if np.any(iface):
            nu = qn[iface]
            th_if = TH[iface]
            nu_mean = np.mean(nu)
            xi2 = np.mean((nu / (nu_mean + 1e-12)) * np.cos(2 * th_if))
            hp = np.mean((nu / (nu_mean + 1e-12)) * np.cos(th_if) ** 2)
            ht = np.mean((nu / (nu_mean + 1e-12)) * np.sin(th_if) ** 2)
        else:
            nu_mean = np.nan
            xi2 = np.nan
            hp = np.nan
            ht = np.nan

        rows.append(dict(step=n, S=area, epsilon2=eps2, Nu_mean=nu_mean, xi2=xi2, H_parallel=hp, H_perp=ht))

    df = pd.DataFrame(rows)
    df["H"] = np.gradient(df["S"].values) / np.maximum(df["S"].values, 1e-12)
    df["sigma2"] = (df["H_parallel"] - df["H_perp"]) ** 2 / 3.0
    df.to_csv(out / "active_core_diagnostics.csv", index=False)

    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    ax[0, 0].plot(df["step"], df["S"]); ax[0, 0].set_title("Ice area S")
    ax[0, 1].plot(df["step"], df["epsilon2"]); ax[0, 1].set_title("epsilon2")
    ax[1, 0].plot(df["step"], df["Nu_mean"]); ax[1, 0].set_title("Mean Nu")
    ax[1, 1].plot(df["step"], df["xi2"]); ax[1, 1].set_title("xi2")
    for a in ax.ravel():
        a.set_xlabel("step")
    fig.tight_layout()
    fig.savefig(out / "active_core_diagnostics.png", dpi=150)


if __name__ == "__main__":
    main()
