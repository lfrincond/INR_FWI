# edition2026/fwi_utils/wavelets.py
import numpy as np


def make_morlet_wavelet(t_values, f0_khz, sigma=4.0, t0_ms=None):
    """
    Generate a real Morlet wavelet.

    The dimensionless ``sigma`` controls the width of the Gaussian envelope
    relative to the dominant period:

        sigma_t = sigma / (2*pi*f0)

    This avoids the common mistake of using a few milliseconds as the envelope
    width for a 10 Hz wavelet, which collapses the Morlet into a spike.

    Parameters
    ----------
    t_values : array-like
        Time samples in ms (e.g. geometry.time_axis.time_values).
    f0_khz : float
        Dominant frequency in kHz (same units as Devito's f0 parameter).
    sigma : float
        Dimensionless envelope width. Larger = more oscillations under the
        Gaussian envelope.
    t0_ms : float or None
        Centre time in ms. If None, the wavelet is shifted far enough from
        t=0 to be approximately causal.

    Returns
    -------
    np.ndarray of shape (nt, 1), dtype float64
        Morlet wavelet ready to pass to inject_wavelet().
    """
    if f0_khz <= 0:
        raise ValueError("f0_khz must be positive")
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    t = np.asarray(t_values, dtype=np.float64)
    sigma_t = sigma / (2.0 * np.pi * f0_khz)
    centre = max(1.0 / f0_khz, 3.0 * sigma_t) if t0_ms is None else float(t0_ms)
    tau = t - centre

    correction = np.exp(-0.5 * sigma**2)
    envelope = np.exp(-tau**2 / (2.0 * sigma_t**2))
    w = (np.cos(2.0 * np.pi * f0_khz * tau) - correction) * envelope

    peak = np.max(np.abs(w))
    if peak > 0:
        w = w / peak
    return w.reshape(-1, 1)


def inject_wavelet(target, wavelet_array, name='src'):
    """
    Overwrite a Devito source object with a custom wavelet.

    In current Devito examples, ``geometry.src`` is a factory property: every access
    creates a new source object. Passing an AcquisitionGeometry here therefore returns
    an explicit source object that should be passed to ``solver.forward(src=...)``.

    Parameters
    ----------
    target : AcquisitionGeometry or PointSource-like
        Geometry used to create a source, or an existing source object with ``.data``.
    wavelet_array : array-like
        Wavelet values. Shape (nt,) or (nt, npoint). Will be cast to float32.
    name : str
        Name for the created source when ``target`` is an AcquisitionGeometry.

    Returns
    -------
    PointSource-like
        Source object containing the injected wavelet.
    """
    source = target.new_src(name=name) if hasattr(target, 'new_src') else target
    if not hasattr(source, 'data'):
        raise TypeError("target must be an AcquisitionGeometry or source object with .data")

    nt, npoint = source.data.shape
    arr = np.asarray(wavelet_array, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape[0] != nt:
        raise ValueError(f"wavelet length {arr.shape[0]} does not match source nt {nt}")
    if arr.shape[1] == 1 and npoint != 1:
        arr = np.repeat(arr, npoint, axis=1)
    if arr.shape != source.data.shape:
        raise ValueError(f"wavelet shape {arr.shape} does not match source data {source.data.shape}")

    source.data[:] = arr
    return source
