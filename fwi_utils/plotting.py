# edition2026/fwi_utils/plotting.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.axes_grid1 import make_axes_locatable


def plot_velocity_clim(model, source=None, receiver=None, colorbar=True,
                       cmap=None, vmin=None, vmax=None, name=None,
                       dpi=500, savepath=None):
    """
    Plot a 2-D velocity model with optional source and receiver overlays.

    Parameters
    ----------
    model : devito Model
        Velocity model object (must have .vp, .nbl, .domain_size, .origin attributes).
    source : np.ndarray, optional
        Source positions, shape (n, 2). Plotted as red circles.
    receiver : np.ndarray, optional
        Receiver positions, shape (n, 2). Plotted as green diamonds.
    colorbar : bool
        Show colorbar labelled "Velocity (km/s)".
    cmap : str or Colormap
        Matplotlib colormap.
    vmin, vmax : float, optional
        Colorscale limits. Defaults to data range.
    name : str, optional
        Plot title.
    dpi : int
        Figure DPI used for display/save.
    savepath : str, optional
        If provided, save the figure to this path.
    """
    fig, ax = plt.subplots(dpi=dpi)

    domain_size = 1.e-3 * np.array(model.domain_size)

    extent = [
        model.origin[0],
        model.origin[0] + domain_size[0],
        model.origin[1] + domain_size[1],
        model.origin[1],
    ]

    slices = tuple(slice(model.nbl, -model.nbl) for _ in range(2))

    field = (
        model.vp.data[slices]
        if getattr(model, "vp", None) is not None
        else model.lam.data[slices]
    )

    if vmin is None:
        vmin = np.min(field)
    if vmax is None:
        vmax = np.max(field)

    plot = ax.imshow(
        np.transpose(field),
        animated=True,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=extent,
    )

    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")

    if name is not None:
        ax.set_title(name)

    if receiver is not None:
        ax.scatter(
            1e-3 * receiver[:, 0],
            1e-3 * receiver[:, 1],
            s=25,
            c="green",
            marker="D",
        )

    if source is not None:
        ax.scatter(
            1e-3 * source[:, 0],
            1e-3 * source[:, 1],
            s=25,
            c="red",
            marker="o",
        )

    ax.set_xlim(model.origin[0], model.origin[0] + domain_size[0])
    ax.set_ylim(model.origin[1] + domain_size[1], model.origin[1])

    if colorbar:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        cbar = fig.colorbar(plot, cax=cax)
        cbar.set_label("Velocity (km/s)")

    if savepath is not None:
        fig.savefig(savepath, dpi=dpi, bbox_inches="tight")

    plt.show()


def slice_shotrecord(rec, case):
    """
    Slice a shot record array to extract receivers from one acquisition side.

    Parameters
    ----------
    rec : np.ndarray
        Shot record data, shape (nt, total_receivers).
    case : int
        Side: 1=top (first quarter), 2=left (second quarter),
              3=bottom (third quarter), 4=right (last quarter).

    Returns
    -------
    np.ndarray of shape (nt, nreceivers_per_side)
    """
    n = rec.shape[1]
    slices = {1: slice(None, n//4), 2: slice(n//4, n//2),
              3: slice(n//2, 3*n//4), 4: slice(3*n//4, None)}
    return rec[:, slices[case]]


def plot_shotrecord_array(rec, model, t0, tn, case_rcv, colorbar=True,
                          name=None, dpi=500, savepath=None):
    """
    Plot shot records (receiver gathers) for one or multiple acquisition sides.

    Parameters
    ----------
    rec : np.ndarray
        Shot record data, shape (nt, total_receivers).
    model : devito Model
        Used only for domain_size and origin metadata.
    t0 : float
        Start time in ms.
    tn : float
        End time in ms.
    case_rcv : int
        Encodes which sides are present (e.g. 1234 = all four sides).
        Each decimal digit maps to one side panel.
    colorbar : bool
        Show colorbar on the rightmost panel.
    name : str, optional
        Overall figure title.
    dpi : int
        Figure DPI used for display/save.
    savepath : str, optional
        If provided, save the figure to this path.
    """
    scale = np.max(np.abs(rec)) / 10.0

    extent = [
        model.origin[0],
        model.origin[0] + 1e-3 * model.domain_size[0],
        1e-3 * tn,
        t0,
    ]

    digits = [int(d) for d in str(case_rcv)]
    num_plots = len(digits)

    fig, axes = plt.subplots(
        1,
        num_plots,
        figsize=(5 * num_plots, 5),
        dpi=dpi,
    )

    if num_plots == 1:
        axes = [axes]

    if name is not None:
        fig.suptitle(name, fontsize=16, fontweight="bold")

    labels = {
        1: "Top",
        2: "Left",
        3: "Bottom",
        4: "Right",
    }

    for idx, d in enumerate(digits):
        rec_slice = slice_shotrecord(rec, d)

        im = axes[idx].imshow(
            rec_slice,
            vmin=-scale,
            vmax=scale,
            cmap="gray",
            extent=extent,
        )

        axes[idx].set_title(f"{labels[d]} receivers")
        axes[idx].set_xlabel("Distance (km)")

        if idx == 0:
            axes[idx].set_ylabel("Time (s)")

    if colorbar:
        divider = make_axes_locatable(axes[-1])
        cax = divider.append_axes("right", size="5%", pad=0.05)
        fig.colorbar(im, cax=cax)

    plt.tight_layout()

    if savepath is not None:
        fig.savefig(savepath, dpi=dpi, bbox_inches="tight")

    plt.show()
