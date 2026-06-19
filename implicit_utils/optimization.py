import numpy as np

from .bridge import vjp_devito_to_siren


def run_inr_fwi(siren, optimizer, vp_inr, vp_bkg_data, true_model, geometry,
                source_locations, solver, coords, nbl, iterations, batch_size,
                vmin, vmax, nshots, mult, **fwi_kwargs):
    """
    Run FWI with SIREN implicit neural reparametrisation.

    Each iteration:
      1. Forward pass: SIREN(coords) → δvp
      2. vp = clip(vp_background + δvp, vmin, vmax), fill vp_inr
      3. Sample batch_size shots; compute Devito FWI gradient
      4. Back-propagate adjoint gradient through SIREN via VJP
      5. Step optimizer

    Parameters
    ----------
    siren            : SIREN  — the network being optimised
    optimizer        : torch.optim.Optimizer  — e.g. Adam
    vp_inr           : devito.Function  — mutable velocity field on model.grid;
                       caller initialises full grid to vp_bkg before calling
    vp_bkg_data      : np.ndarray (nx, nz)  — fixed background velocity (km/s)
    true_model       : devito Model  — reference model for observed data
    geometry         : AcquisitionGeometry
    source_locations : np.ndarray (nshots*mult, 2)  — all source positions
    solver           : AcousticWaveSolver
    coords           : torch.Tensor (nx*nz, 2)  — normalised coordinate grid
    nbl              : int  — absorbing boundary cells
    iterations       : int  — total gradient steps
    batch_size       : int  — shots per gradient step
    vmin, vmax       : float  — velocity box constraint (km/s)
    nshots           : int  — shots per acquisition side
    mult             : int  — number of acquisition sides
    **fwi_kwargs     : passed through to fwi_gradient (e.g. objective_type,
                       freq_filter, wavelet_obs, wavelet_inv)

    Returns
    -------
    history    : np.ndarray (iterations,)  — scaled misfit per iteration
    vp_history : list of np.ndarray (nx, nz)  — physical vp after each step
    """
    from fwi_utils import fwi_gradient

    shape = true_model.shape
    total_shots = nshots * mult
    history, vp_history = [], []

    for it in range(iterations):
        # ── 1. SIREN forward pass (with computation graph) ────────────────────
        vp_pred = siren(coords)  # (nx*nz, 1)

        # ── 2. Assemble physical velocity ──────────────────────────────────────
        delta_vp = vp_pred.detach().numpy().reshape(shape)
        vp_unclipped = vp_bkg_data + delta_vp
        clip_mask = (vp_unclipped < vmin) | (vp_unclipped > vmax)
        vp_np = np.clip(vp_unclipped, vmin, vmax).astype(np.float32)
        vp_inr.data[nbl:shape[0]+nbl, nbl:shape[1]+nbl] = vp_np

        # ── 3. Mini-batch shot selection ──────────────────────────────────────
        n_batch = min(batch_size, total_shots)
        batch_idx = np.random.choice(total_shots, size=n_batch, replace=False)
        batch_locs = source_locations[batch_idx]

        # ── 4. Devito FWI gradient on batch ───────────────────────────────────
        phi, grad_m = fwi_gradient(
            vp_in=vp_inr,
            true_model=true_model,
            geometry=geometry,
            nshots=n_batch,
            source_locations=batch_locs,
            solver=solver,
            mult=1,
            **fwi_kwargs,
        )
        # Scale misfit to full-dataset equivalent
        phi_scaled = phi * total_shots / n_batch

        if not np.isfinite(phi_scaled):
            print(f'  INR-FWI iter {it+1:3d}  φ = {phi_scaled}  [diverged — stopping]')
            break

        # ── 5. VJP through SIREN → optimizer step ─────────────────────────────
        optimizer.zero_grad()
        vjp_devito_to_siren(grad_m.data, vp_np, vp_pred, nbl, clip_mask=clip_mask)
        optimizer.step()

        history.append(phi_scaled)
        vp_history.append(vp_np.copy())
        print(f'  INR-FWI iter {it+1:3d}  φ = {phi_scaled:.4f}')

    return np.array(history), vp_history
