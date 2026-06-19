<p align="center">
  <img src="inr_imag/01_fig.png" alt="Implicit Neural Representation for Full-Waveform Inversion" width="700"/>
</p>

# INR-FWI: Implicit Neural Representation for Full-Waveform Inversion

Course material for **Seismic Imaging (2026)** — Università di Pisa.

This repository implements seismic full-waveform inversion (FWI) using a SIREN (Sinusoidal Representation Network) as an implicit neural reparametrisation of the velocity model. Instead of directly updating a pixel-grid velocity, the network weights θ are optimised so that `SIREN(x, z; θ) → δvp`, regularising the inversion through the network's inductive bias toward smooth, band-limited functions.

<p align="center">
  <img src="inr_imag/02_fig.png" alt="INR-FWI method diagram and results" width="800"/>
</p>

## Method

The gradient chain at each iteration:

1. `SIREN(coords; θ)` → `δvp`  &nbsp;(PyTorch, graph retained)
2. `vp = clip(vp_bkg + δvp, vmin, vmax)` → fill Devito field
3. Devito forward + adjoint on a mini-batch of shots → `∂φ/∂m`
4. Chain rule: `∂φ/∂vp = ∂φ/∂m · (−2/vp³)`, then `δvp.backward(∂φ/∂vp)` → `∂φ/∂θ`
5. Adam/SGD step on θ

## Repository Structure

```
INR_FWI_github/
├── implicit_FWI.ipynb       # main notebook
├── c_model.npy              # true velocity model (101×101 grid, km/s)
├── fwi_utils/               # classical FWI utilities
│   ├── geometry.py          # source/receiver coordinate generation
│   ├── gradient.py          # adjoint-state FWI gradient (L2/L1/xcorr)
│   ├── imaging.py           # Devito RTM imaging operator
│   ├── optimization.py      # GD, Adam, L-BFGS, SCG optimisers
│   ├── plotting.py          # velocity model and shot record plots
│   └── wavelets.py          # Ricker / Morlet wavelet utilities
├── implicit_utils/          # INR-FWI utilities
│   ├── siren.py             # SineLayer and SIREN network
│   ├── bridge.py            # coordinate grid builder + VJP Devito→PyTorch
│   └── optimization.py      # run_inr_fwi training loop
└── inr_imag/                # figures
    ├── 01_fig.png           # title slide
    └── 02_fig.png           # method diagram and inversion result
```

## Dependencies

- [Devito](https://github.com/devitocodes/devito) — acoustic wave simulation and adjoint-state gradients
- [PyTorch](https://pytorch.org/) — SIREN network and autograd
- NumPy, SciPy, Matplotlib

```bash
pip install git+https://github.com/devitocodes/devito.git torch numpy scipy matplotlib
```

## Running

```bash
git clone [<repo-url>](https://github.com/lfrincond/INR_FWI.git)
cd INR_FWI_github
jupyter notebook implicit_FWI.ipynb
```

All hyperparameters (SIREN width/depth, learning rate, batch size, acquisition geometry, wavelet type) are collected in **Section 0 – Configuration** at the top of the notebook.

## Running on Google Colab

Open `implicit_FWI.ipynb` directly from GitHub in Colab. Before the first code cell, add:

```python
!pip install git+https://github.com/devitocodes/devito.git torch --quiet
!git clone <repo-url>
import os; os.chdir('INR_FWI_github')
```
