# edition2026/fwi_utils/gradient.py
import numpy as np

from .wavelets import inject_wavelet


# ── Pure-numpy residual helpers (unit-testable without Devito) ────────────────

def _l2_residual_array(d_syn, d_obs):
    """
    L2 (least-squares) residual and misfit.

    Returns
    -------
    residual : np.ndarray  — adjoint source (d_syn - d_obs)
    phi : float            — 0.5 * ||d_syn - d_obs||^2
    """
    diff = d_syn - d_obs
    return diff, 0.5 * float(np.sum(diff**2))


def _l1_residual_array(d_syn, d_obs):
    """
    L1 (robust / sparse) residual and misfit.

    More robust to outliers than L2 because the gradient saturates at ±1
    for large residuals instead of growing linearly.

    Returns
    -------
    residual : np.ndarray  — adjoint source sign(d_syn - d_obs)
    phi : float            — ||d_syn - d_obs||_1
    """
    diff = d_syn - d_obs
    return np.sign(diff), float(np.sum(np.abs(diff)))


def _xcorr_residual_array(d_syn, d_obs):
    """
    Normalised cross-correlation misfit and adjoint source.

    phi = -<d_syn, d_obs> / (||d_syn|| ||d_obs||)

    Ranges from -1 (perfect correlation, minimum misfit) to +1.
    Amplitude-independent — less sensitive to cycle skipping than L2
    because it measures phase alignment, not absolute amplitudes.

    Returns
    -------
    residual : np.ndarray  — adjoint source (gradient w.r.t. d_syn)
    phi : float            — normalised negative cross-correlation
    """
    a = float(np.sqrt(np.sum(d_syn**2))) + 1e-10
    b = float(np.sqrt(np.sum(d_obs**2))) + 1e-10
    c = float(np.sum(d_syn * d_obs))
    phi = -c / (a * b)
    residual = (c / (a**2) * d_syn - d_obs) / (a * b)
    return residual, phi


# ── Frequency helpers ─────────────────────────────────────────────────────────

def bandpass_data(data, dt_ms, f_max_hz):
    """
    Apply a zero-phase Butterworth low-pass filter along the time axis (axis 0).

    Parameters
    ----------
    data : np.ndarray
        Shot record array, shape (nt, nreceivers).
    dt_ms : float
        Time sample interval in milliseconds.
    f_max_hz : float
        Low-pass cut-off frequency in Hz.

    Returns
    -------
    np.ndarray — filtered array, same shape as input.
    """
    from scipy.signal import butter, sosfiltfilt
    dt_s = dt_ms * 1e-3
    nyq = 0.5 / dt_s
    Wn = min(f_max_hz / nyq, 0.99)
    if Wn >= 0.99:
        return data
    sos = butter(4, Wn, btype='low', output='sos')
    return sosfiltfilt(sos, data, axis=0)


def normalize_freq_stages(freq_stages):
    """
    Normalise freq_stages to a list.

    Accepts a scalar (single-stage FWI) or a list (frequency marching).

    Parameters
    ----------
    freq_stages : float or list of float
        Single cut-off frequency (Hz) or ordered list of cut-off frequencies.

    Returns
    -------
    list of float
    """
    if np.isscalar(freq_stages):
        return [freq_stages]
    return list(freq_stages)


# ── Devito-dependent functions ────────────────────────────────────────────────

def update_with_box(vp, alpha, dm, vmin=2.0, vmax=3.5):
    """
    Apply in-place gradient update to vp with box (bound) constraints.

    vp_new = clip(vp + alpha * dm, vmin, vmax)

    Parameters
    ----------
    vp : devito Function  — velocity field to update
    alpha : float         — step size
    dm : devito Function  — gradient direction (update direction)
    vmin, vmax : float    — velocity bounds in km/s
    """
    vp.data[:] = np.clip(vp.data + alpha * dm.data, vmin, vmax)


def fwi_gradient(vp_in, true_model, geometry, nshots, source_locations, solver, mult,
                 objective_type='L2', freq_filter=None,
                 wavelet_obs=None, wavelet_inv=None):
    """
    Compute the FWI misfit and gradient for all shots via the adjoint state method.

    For each shot, the forward wavefield is computed with the true model (observed data)
    and the current model (synthetic data). The residual is back-propagated to form the
    gradient of the misfit with respect to squared slowness m = 1/vp².

    Parameters
    ----------
    vp_in : devito Function     — current velocity model (being updated)
    true_model : devito Model   — reference true model (provides observed data)
    geometry : AcquisitionGeometry
    nshots : int                — number of shots per acquisition side
    source_locations : np.ndarray  — shape (nshots*mult, 2) source positions
    solver : AcousticWaveSolver
    mult : int                  — number of acquisition sides (len of digits in case_src)
    objective_type : str        — 'L2' | 'L1' | 'xcorr'
    freq_filter : float or None — if set, low-pass both d_obs and d_syn at this Hz
                                  before residual computation (Option A multiscale)
    wavelet_obs : np.ndarray or None — shape (nt, 1), float32; wavelet used to compute
                                       observed data. If None, uses geometry.src as-is.
    wavelet_inv : np.ndarray or None — shape (nt, 1), float32; wavelet used to compute
                                       synthetic data and gradient. If None, uses geometry.src as-is.

    Returns
    -------
    objective : float           — total misfit value summed over all shots
    grad : devito Function      — gradient ∂φ/∂m accumulated over all shots
    """
    from devito import Function
    from examples.seismic import Receiver
    grad = Function(name="grad", grid=true_model.grid)
    residual = Receiver(name='residual', grid=true_model.grid,
                        time_range=geometry.time_axis,
                        coordinates=geometry.rec_positions)
    d_obs = Receiver(name='d_obs', grid=true_model.grid,
                     time_range=geometry.time_axis,
                     coordinates=geometry.rec_positions)
    d_syn = Receiver(name='d_syn', grid=true_model.grid,
                     time_range=geometry.time_axis,
                     coordinates=geometry.rec_positions)
    objective = 0.0
    dt_ms = geometry.time_axis.step
    custom_src = None
    if wavelet_obs is not None or wavelet_inv is not None:
        first_wavelet = wavelet_obs if wavelet_obs is not None else wavelet_inv
        custom_src = inject_wavelet(geometry, first_wavelet)

    for i in range(nshots * mult):
        geometry.src_positions[0, :] = source_locations[i, :]
        if custom_src is not None:
            custom_src.coordinates.data[0, :] = source_locations[i, :]

        if wavelet_obs is not None:
            inject_wavelet(custom_src, wavelet_obs)
        solver.forward(src=custom_src if wavelet_obs is not None else None,
                       vp=true_model.vp, rec=d_obs)

        if wavelet_inv is not None:
            inject_wavelet(custom_src, wavelet_inv)
        _, u0, _ = solver.forward(src=custom_src if wavelet_inv is not None else None,
                                  vp=vp_in, save=True, rec=d_syn)

        obs = d_obs.data.copy()
        syn = d_syn.data.copy()
        if freq_filter is not None:
            obs = bandpass_data(obs, dt_ms, freq_filter)
            syn = bandpass_data(syn, dt_ms, freq_filter)

        if objective_type == 'L2':
            res_arr, phi = _l2_residual_array(syn, obs)
        elif objective_type == 'L1':
            res_arr, phi = _l1_residual_array(syn, obs)
        elif objective_type == 'xcorr':
            res_arr, phi = _xcorr_residual_array(syn, obs)
        else:
            raise ValueError(f"objective_type must be 'L2', 'L1', or 'xcorr', got '{objective_type}'")

        residual.data[:] = res_arr
        objective += phi
        solver.gradient(rec=residual, u=u0, vp=vp_in, grad=grad)

    return objective, grad
