# edition2026/fwi_utils/__init__.py
from .geometry import generate_source_locations, generate_receiver_coordinates
from .plotting import plot_velocity_clim, plot_shotrecord_array, slice_shotrecord
from .wavelets import make_morlet_wavelet, inject_wavelet
from .gradient import (fwi_gradient, update_with_box,
                       bandpass_data, normalize_freq_stages,
                       _l2_residual_array, _l1_residual_array, _xcorr_residual_array)
from .optimization import (run_gradient_descent, run_adam, run_lbfgs, run_scg)
try:
    from .imaging import ImagingOperator
except ModuleNotFoundError as exc:
    if exc.name != 'devito':
        raise

    def ImagingOperator(*args, **kwargs):
        raise ModuleNotFoundError("devito is required to use ImagingOperator")

__all__ = [
    'generate_source_locations', 'generate_receiver_coordinates',
    'plot_velocity_clim', 'plot_shotrecord_array', 'slice_shotrecord',
    'make_morlet_wavelet', 'inject_wavelet',
    'fwi_gradient', 'update_with_box', 'bandpass_data', 'normalize_freq_stages',
    '_l2_residual_array', '_l1_residual_array', '_xcorr_residual_array',
    'run_gradient_descent', 'run_adam', 'run_lbfgs', 'run_scg',
    'ImagingOperator',
]
