import os
import numpy as np
import matplotlib.pyplot as plt

def plot_phi_vs_poisson_heatmap(delta_grid, m_vals, lam_vals,
                                ax=None, outname=None, draw_contour=False):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6,5))
    X, Y = np.meshgrid(m_vals, lam_vals)
    cf = ax.contourf(X, Y, delta_grid,
                     levels=50, cmap="RdBu_r",
                     vmin=np.nanmin(delta_grid),
                     vmax=np.nanmax(delta_grid))
    if draw_contour:
        ax.contour(X, Y, delta_grid, levels=[0], colors="k", linewidths=1)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\mu/\nu$")
    ax.set_ylabel(r"$\lambda$")
    ax.set_title("Where φ-closure beats pure-Poisson (Δ>0)")
    if own and outname:
        cbar = fig.colorbar(cf, ax=ax)
        cbar.set_label(r"$\Delta = \mathrm{RMSE}_{\rm Pois}-\mathrm{RMSE}_\phi$")
        fig.tight_layout()
        path = os.path.join(os.path.dirname(__file__), "data", outname)
        fig.savefig(path, bbox_inches="tight", pad_inches=0, dpi=300)
        print(f"[helpers] saved {outname}")
        plt.close(fig)
    return ax

def plot_delta_contour_heatmap(delta_contour_grid, m_vals, lam_vals,
                               ax=None, outname=None):
    return plot_phi_vs_poisson_heatmap(
        delta_contour_grid, m_vals, lam_vals,
        ax=ax, outname=outname, draw_contour=True
    )

def plot_delta_mask_heatmap(mask_grid, m_vals, lam_vals,
                            ax=None, outname=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6,5))
    X, Y = np.meshgrid(m_vals, lam_vals)
    pcm = ax.pcolormesh(X, Y, mask_grid, cmap="Greys", shading="auto")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\mu/\nu$")
    ax.set_ylabel(r"$\lambda$")
    ax.set_title("Δ > 0 mask")
    if own and outname:
        cbar = fig.colorbar(pcm, ax=ax)
        cbar.set_label("mask")
        fig.tight_layout()
        path = os.path.join(os.path.dirname(__file__), "data", outname)
        fig.savefig(path, bbox_inches="tight", pad_inches=0, dpi=300)
        print(f"[helpers] saved {outname}")
        plt.close(fig)
    return ax

def plot_delta_heatmap(delta_contour_grid, m_vals, lam_vals,
                       ax=None, outname=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6,5))
    X, Y = np.meshgrid(m_vals, lam_vals)
    cf = ax.contourf(X, Y, delta_contour_grid,
                     levels=50, cmap="RdBu_r",
                     vmin=np.nanmin(delta_contour_grid),
                     vmax=np.nanmax(delta_contour_grid))
    ax.set_xscale("log")
    ax.set_xlabel(r"$\mu/\nu$")
    ax.set_ylabel(r"$\lambda$")
    ax.set_title("Δ-heat map")
    if own and outname:
        cbar = fig.colorbar(cf, ax=ax)
        cbar.set_label(r"$\Delta$")
        fig.tight_layout()
        path = os.path.join(os.path.dirname(__file__), "data", outname)
        fig.savefig(path, bbox_inches="tight", pad_inches=0, dpi=300)
        print(f"[helpers] saved {outname}")
        plt.close(fig)
    return ax
