# dric_divine_closure/plots.py

import os
import numpy as np
import matplotlib.pyplot as plt

def plot_phi_vs_poisson_heatmap(delta_grid, m_vals, lam_vals, outname="phi_vs_pois.png"):
    """
    Plot Δ = L_pois − L_phi from a precomputed 2D grid (lam_vals×m_vals)
    and export it with zero padding to data/<outname>.

    m_vals:  1D array of μ/ν (x-axis)
    lam_vals:1D array of λ   (y-axis)
    delta_grid: shape (len(lam_vals), len(m_vals)) with Δ values
    outname:  filename (in your package's data/ folder) to save the PNG
    """
    # 1) build the figure
    fig, ax = plt.subplots(figsize=(6, 5))
    X, Y = np.meshgrid(m_vals, lam_vals)
    cntr = ax.contourf(
        X, Y, delta_grid,
        levels=50, cmap="RdBu_r",
        vmin=np.min(delta_grid), vmax=np.max(delta_grid)
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("m = μ/ν")
    ax.set_ylabel("λ")
    ax.set_title("Δ = L_pois − L_phi (φ-closure beats Poisson where Δ > 0)")

    cbar = fig.colorbar(cntr, ax=ax)
    cbar.set_label("Δ (Poisson − φ)")

    # 2) lay everything out
    plt.tight_layout()

    # 3) compute path to data/ and save with zero border
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    outpath = os.path.join(data_dir, outname)
    fig.savefig(
        outpath,
        bbox_inches="tight",
        pad_inches=0,
        dpi=300
    )
    print(f"[plots.py] saved heatmap → {outpath!r}")

    return fig, ax


def plot_delta_contour_heatmap(delta_grid, m_vals, lam_vals,
                               outname="contour.png"):
    """
    Plot your continuous Δ-contour map, then save to data/contour.png
    with zero padding.
    """
    fig, ax = plt.subplots(figsize=(6,5))
    X, Y = np.meshgrid(m_vals, lam_vals)
    cntr = ax.contourf(
        X, Y, delta_grid,
        levels=50, cmap="RdBu_r",
        vmin=np.min(delta_grid), vmax=np.max(delta_grid)
    )
    ax.set_xscale("log")
    ax.set_xlabel("μ/ν");  ax.set_ylabel("λ")
    ax.set_title("Where φ-closure outperforms Poisson (Δ>0)")
    plt.tight_layout()
    _save_zeropad(fig, outname)
    return fig, ax

def plot_delta_mask_heatmap(mask_grid, m_vals, lam_vals,
                            outname="mask.png"):
    """
    Plot your binary “Δ>0” mask (e.g. mask_grid of 0/1),
    then save to data/mask.png with zero padding.
    """
    fig, ax = plt.subplots(figsize=(6,5))
    X, Y = np.meshgrid(m_vals, lam_vals)
    pcm = ax.pcolormesh(
        X, Y, mask_grid,
        cmap="Greys", shading="auto"
    )
    ax.set_xscale("log")
    ax.set_xlabel("μ/ν");  ax.set_ylabel("λ")
    ax.set_title("Δ > 0 mask")
    plt.tight_layout()
    _save_zeropad(fig, outname)
    return fig, ax

def _save_zeropad(fig, outname):
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, outname)
    fig.savefig(path,
                bbox_inches="tight",
                pad_inches=0,
                dpi=300)
    print(f"[plots.py] saved {outname} → {path!r}")

if __name__ == "__main__":
    import os
    import numpy as _np
    from dric_divine_closure.plots import (
        plot_phi_vs_poisson_heatmap,
        plot_delta_contour_heatmap,
        plot_delta_mask_heatmap,
    )

    # ─── point this at your package's data/ folder ───
    data_dir = os.path.join(os.path.dirname(__file__), "data")

    # 1) load your precomputed grids
    m_vals             = _np.load(os.path.join(data_dir, "m_vals.npy"))
    lam_vals           = _np.load(os.path.join(data_dir, "lam_vals.npy"))
    delta_phi_grid     = _np.load(os.path.join(data_dir, "delta_phi_grid.npy"))
    delta_contour_grid = _np.load(os.path.join(data_dir, "delta_contour_grid.npy"))
    mask_grid          = _np.load(os.path.join(data_dir, "mask_grid.npy"))

    # 2) regenerate the zero-padded PNGs
    plot_phi_vs_poisson_heatmap(   delta_phi_grid,     m_vals, lam_vals)
    plot_delta_contour_heatmap(    delta_contour_grid, m_vals, lam_vals)
    plot_delta_mask_heatmap(       mask_grid,          m_vals, lam_vals)

