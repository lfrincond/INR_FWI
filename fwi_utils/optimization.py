# edition2026/fwi_utils/optimization.py
import numpy as np


def _adam_step(x, grad, m, v, t, lr, beta1, beta2, eps):
    """
    One Adam parameter update step. Pure numpy — no Devito required.

    Implements the Adam update rule with bias correction:
        m_t = β₁ m_{t-1} + (1-β₁) g_t
        v_t = β₂ v_{t-1} + (1-β₂) g_t²
        m̂_t = m_t / (1 - β₁^t)
        v̂_t = v_t / (1 - β₂^t)
        x_t = x_{t-1} - lr * m̂_t / (√v̂_t + ε)

    Parameters
    ----------
    x : np.ndarray  — current parameter values
    grad : np.ndarray  — gradient at current step
    m : np.ndarray  — first moment (running mean of grad)
    v : np.ndarray  — second moment (running mean of grad²)
    t : int  — step counter (1-indexed)
    lr : float  — learning rate
    beta1, beta2 : float  — moment decay rates (typical: 0.9, 0.999)
    eps : float  — numerical stability constant (typical: 1e-8)

    Returns
    -------
    x_new, m_new, v_new : np.ndarray, np.ndarray, np.ndarray
    """
    m = beta1 * m + (1.0 - beta1) * grad
    v = beta2 * v + (1.0 - beta2) * grad**2
    m_hat = m / (1.0 - beta1**t)
    v_hat = v / (1.0 - beta2**t)
    x = x - lr * m_hat / (np.sqrt(v_hat) + eps)
    return x, m, v


def run_gradient_descent(vp, grad_fn, iterations, step_scale=0.05, vmin=2.0, vmax=3.5):
    """
    Run gradient descent FWI with step normalised by max gradient value.

    Parameters
    ----------
    vp : devito Function  — velocity model (updated in-place)
    grad_fn : callable    — grad_fn(vp) → (phi, grad); phi: float, grad: devito Function
    iterations : int
    step_scale : float    — α = step_scale / mmax(grad)
    vmin, vmax : float    — velocity box constraint bounds (km/s)

    Returns
    -------
    history : np.ndarray, shape (iterations,)  — misfit per iteration
    vp_history : list of np.ndarray  — vp.data.copy() after each update
    """
    from devito import mmax
    from .gradient import update_with_box
    history, vp_history = [], []
    for i in range(iterations):
        phi, direction = grad_fn(vp)
        history.append(phi)
        max_grad = float(mmax(direction))
        if max_grad <= 0 or not np.isfinite(max_grad):
            vp_history.append(vp.data.copy())
            print(f'  GD iter {i+1:3d}  φ = {phi:.4f}  [zero gradient, skipping update]')
            continue
        alpha = step_scale / max_grad
        update_with_box(vp, alpha, direction, vmin=vmin, vmax=vmax)
        vp_history.append(vp.data.copy())
        print(f'  GD iter {i+1:3d}  φ = {phi:.4f}')
    return np.array(history), vp_history


def run_adam(vp, grad_fn, iterations, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8,
             vmin=2.0, vmax=3.5):
    """
    Run Adam FWI with adaptive moment estimation.

    Parameters
    ----------
    vp : devito Function  — velocity model (updated in-place)
    grad_fn : callable    — grad_fn(vp) → (phi, grad)
    iterations : int
    lr : float      — learning rate (Adam α)
    beta1 : float   — first moment decay (typical 0.9)
    beta2 : float   — second moment decay (typical 0.999)
    eps : float     — numerical stability (typical 1e-8)
    vmin, vmax : float  — velocity box constraint bounds (km/s)

    Returns
    -------
    history : np.ndarray, vp_history : list of np.ndarray
    """
    m = np.zeros_like(vp.data)
    v = np.zeros_like(vp.data)
    history, vp_history = [], []
    for t in range(1, iterations + 1):
        phi, direction = grad_fn(vp)
        history.append(phi)
        vp.data[:], m, v = _adam_step(vp.data, direction.data, m, v, t, lr, beta1, beta2, eps)
        vp.data[:] = np.clip(vp.data, vmin, vmax)
        vp_history.append(vp.data.copy())
        print(f'  Adam iter {t:3d}  φ = {phi:.4f}')
    return np.array(history), vp_history


def run_lbfgs(vp, grad_fn, iterations, vmin=2.0, vmax=3.5):
    """
    Run L-BFGS FWI via scipy.optimize.minimize (L-BFGS-B method).

    The Devito gradient is passed as the analytic Jacobian to scipy.
    scipy handles line search and Hessian approximation internally.

    Parameters
    ----------
    vp : devito Function  — velocity model (updated in-place after optimisation)
    grad_fn : callable    — grad_fn(vp) → (phi, grad)
    iterations : int      — maximum number of L-BFGS iterations (scipy maxiter)
    vmin, vmax : float    — per-parameter bounds (km/s)

    Returns
    -------
    history : np.ndarray  — misfit at each function evaluation
    vp_history : list of np.ndarray  — vp.data snapshot at each evaluation
    """
    from scipy.optimize import minimize
    shape = vp.data.shape
    history, vp_history = [], []

    def _obj(x):
        vp.data[:] = x.reshape(shape)
        phi, grad = grad_fn(vp)
        history.append(phi)
        vp_history.append(vp.data.copy())
        print(f'  L-BFGS eval {len(history):3d}  φ = {phi:.4f}')
        return float(phi), grad.data.ravel().astype(np.float64)

    x0 = vp.data.ravel().astype(np.float64)
    bounds = [(vmin, vmax)] * len(x0)
    result = minimize(_obj, x0, method='L-BFGS-B', jac=True, bounds=bounds,
                      options={'maxiter': iterations, 'ftol': 1e-15, 'gtol': 1e-10})
    vp.data[:] = result.x.reshape(shape)
    return np.array(history), vp_history


def run_scg(vp, grad_fn, iterations, vmin=2.0, vmax=3.5):
    """
    Run Scaled Conjugate Gradient FWI via scipy.optimize.minimize (CG method).

    Nonlinear conjugate gradient: avoids Hessian storage by using conjugate
    search directions. Good for large models where L-BFGS memory is a concern.

    Parameters
    ----------
    vp : devito Function  — velocity model (updated in-place after optimisation)
    grad_fn : callable    — grad_fn(vp) → (phi, grad)
    iterations : int      — maximum CG iterations
    vmin, vmax : float    — velocity clipping bounds (km/s); applied per evaluation

    Returns
    -------
    history : np.ndarray, vp_history : list of np.ndarray
    """
    from scipy.optimize import minimize
    shape = vp.data.shape
    history, vp_history = [], []

    def _obj(x):
        vp.data[:] = np.clip(x.reshape(shape), vmin, vmax)
        phi, grad = grad_fn(vp)
        history.append(phi)
        vp_history.append(vp.data.copy())
        print(f'  SCG eval {len(history):3d}  φ = {phi:.4f}')
        return float(phi), grad.data.ravel().astype(np.float64)

    x0 = vp.data.ravel().astype(np.float64)
    result = minimize(_obj, x0, method='CG', jac=True,
                      options={'maxiter': iterations, 'gtol': 1e-10})
    vp.data[:] = np.clip(result.x.reshape(shape), vmin, vmax)
    return np.array(history), vp_history
