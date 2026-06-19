# edition2026/fwi_utils/imaging.py
from devito import TimeFunction, Operator, Eq, solve
from examples.seismic import PointSource


def ImagingOperator(model, image, geometry):
    """
    Build a Devito imaging operator for Reverse Time Migration (RTM).

    The operator backpropagates the data residual from receiver positions and
    computes the zero-lag cross-correlation imaging condition:
        image += -u * v
    where u is the saved forward wavefield and v is the backpropagated wavefield.

    Parameters
    ----------
    model : devito Model
        Velocity model (must have .grid, .m, .damp, .critical_dt, .spacing_map).
    image : devito Function
        Output image accumulator, shape matching model grid.
    geometry : AcquisitionGeometry
        Defines receiver positions and time axis.

    Returns
    -------
    devito Operator
        Ready to run with: op(u=u0, v=v, vp=RTM_model.vp, dt=..., residual=...)
    """
    v = TimeFunction(name='v', grid=model.grid, time_order=2, space_order=4)
    u = TimeFunction(name='u', grid=model.grid, time_order=2, space_order=4,
                     save=geometry.nt)
    eqn = model.m * v.dt2 - v.laplace + model.damp * v.dt.T
    stencil = Eq(v.backward, solve(eqn, v.backward))
    dt = model.critical_dt
    residual = PointSource(name='residual', grid=model.grid,
                           time_range=geometry.time_axis,
                           coordinates=geometry.rec_positions)
    res_term = residual.inject(field=v.backward, expr=residual * dt**2 / model.m)
    image_update = Eq(image, image - u * v)
    return Operator([stencil] + res_term + [image_update], subs=model.spacing_map)
