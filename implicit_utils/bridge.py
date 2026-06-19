import numpy as np
import torch


def build_coord_grid(shape, spacing):
    """
    Build a normalised coordinate tensor for the physical model interior.

    Parameters
    ----------
    shape   : tuple (nx, nz)  — physical model size (excludes nbl boundary)
    spacing : tuple (dx, dz)  — grid spacing in metres

    Returns
    -------
    torch.Tensor of shape (nx*nz, 2), dtype float32, values in [-1, 1]
    """
    nx, nz = shape
    dx, dz = spacing
    xs = np.arange(nx, dtype=np.float32) * dx
    zs = np.arange(nz, dtype=np.float32) * dz
    xs_norm = xs / xs[-1] * 2 - 1 if nx > 1 else np.zeros(nx, dtype=np.float32)
    zs_norm = zs / zs[-1] * 2 - 1 if nz > 1 else np.zeros(nz, dtype=np.float32)
    xx, zz = np.meshgrid(xs_norm, zs_norm, indexing='ij')  # (nx, nz)
    coords = np.stack([xx.ravel(), zz.ravel()], axis=1)       # (nx*nz, 2)
    return torch.tensor(coords, dtype=torch.float32)


def vjp_devito_to_siren(grad_m_data, vp_np, vp_pred_tensor, nbl, clip_mask=None):
    """
    Back-propagate Devito's adjoint gradient through the SIREN network.

    Converts ∂φ/∂m → ∂φ/∂vp via the chain rule (m = 1/vp²),
    then calls vp_pred_tensor.backward() with that vector so PyTorch
    fills .grad on all SIREN parameters.

    Parameters
    ----------
    grad_m_data    : np.ndarray (nx+2*nbl, nz+2*nbl) — Devito grad_m.data
    vp_np          : np.ndarray (nx, nz) — clipped physical velocity used
                     in the forward pass (needed for the chain-rule factor)
    vp_pred_tensor : torch.Tensor (nx*nz, 1) — SIREN output with grad graph
    nbl            : int — number of absorbing boundary cells on each side
    clip_mask      : np.ndarray (nx, nz) bool or None — True where velocity
                     was saturated by the box constraint; those cells contribute
                     zero gradient (∂vp/∂δvp = 0 at a saturated bound)
    """
    nx, nz = vp_np.shape
    g_interior = np.array(grad_m_data[nbl:nx + nbl, nbl:nz + nbl],
                          dtype=np.float32)          # (nx, nz)
    dvp = g_interior * (-2.0 / vp_np**3)            # ∂φ/∂vp, (nx, nz)
    if clip_mask is not None:
        dvp[clip_mask] = 0.0
    grad_vec = torch.tensor(dvp.reshape(-1, 1), dtype=torch.float32)
    vp_pred_tensor.backward(gradient=grad_vec)
