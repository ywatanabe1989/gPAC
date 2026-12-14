#!/usr/bin/env python3
"""Differentiability of gPAC's modulation index (reviewer item G3).

Facts checked here:

* Gradients flow from MI back to the amplitude AND to the phase. Phase binning
  is a softmax over -|phase - centre| / 0.01, not a hard histogram, so the
  phase path is differentiable almost everywhere.
* float64 ``torch.autograd.gradcheck`` passes for both paths (away from the
  measure-zero kinks of |.| and fmod at bin centres / +-pi).
* The phase-path gradient is concentrated near bin edges: with temperature
  0.01 rad, samples more than ~0.03 rad from an edge contribute ~1e-3 of the
  gradient of samples near an edge (printed with ``-s``).
* End to end, dMI/dx through filter -> Hilbert -> MI is finite.
"""

import numpy as np
import pytest
import torch
from gpac import PAC
from gpac.core._ModulationIndex import ModulationIndex

N_BINS = 18
EDGES = np.linspace(-np.pi, np.pi, N_BINS + 1)
CENTRES = EDGES[:-1] + np.pi / N_BINS


def _phases_away_from_kinks(n, seed):
    """Phases at least 0.02 rad from bin centres and from +-pi (kinks of
    |diff| and fmod), so finite differences are well defined."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        p = rng.uniform(-np.pi + 0.02, np.pi - 0.02)
        if np.min(np.abs(p - CENTRES)) > 0.02:
            out.append(p)
    return torch.tensor(out, dtype=torch.float64).reshape(1, 1, 1, 1, n)


def _phases_near_edges(n, seed):
    """Phases within 0.01 rad of an interior bin edge, where the soft-binning
    gradient is large."""
    rng = np.random.default_rng(seed)
    edges = rng.choice(EDGES[1:-1], n)
    p = edges + rng.uniform(-0.01, 0.01, n)
    return torch.tensor(p, dtype=torch.float64).reshape(1, 1, 1, 1, n)


@pytest.fixture(scope="module")
def mi():
    return ModulationIndex(n_bins=N_BINS, temperature=0.01)


def test_mi_output_keeps_float64_precision(mi):
    # Arrange
    ph = _phases_away_from_kinks(32, 0)
    am = torch.rand(1, 1, 1, 1, 32, dtype=torch.float64) + 0.5
    # Act
    out = mi(ph, am)["mi"]
    # Assert
    assert out.dtype == torch.float64


def test_mi_output_stays_float32_for_float32_inputs(mi):
    # Arrange
    ph = _phases_away_from_kinks(32, 0).float()
    am = (torch.rand(1, 1, 1, 1, 32) + 0.5).float()
    # Act
    out = mi(ph, am)["mi"]
    # Assert
    assert out.dtype == torch.float32


def test_gradcheck_amplitude_path(mi):
    # Arrange
    ph = _phases_near_edges(24, 1)
    am = (torch.rand(1, 1, 1, 1, 24, dtype=torch.float64) + 0.5).requires_grad_(True)
    # Act
    ok = torch.autograd.gradcheck(lambda a: mi(ph, a)["mi"], (am,))
    # Assert
    assert ok


def test_gradcheck_phase_path_near_bin_edges(mi):
    # Arrange
    ph = _phases_near_edges(24, 2).requires_grad_(True)
    am = torch.rand(1, 1, 1, 1, 24, dtype=torch.float64) + 0.5
    # Act
    ok = torch.autograd.gradcheck(lambda p: mi(p, am)["mi"], (ph,), eps=1e-7)
    # Assert
    assert ok


def test_gradcheck_phase_path_away_from_kinks(mi):
    # Arrange
    ph = _phases_away_from_kinks(24, 3).requires_grad_(True)
    am = torch.rand(1, 1, 1, 1, 24, dtype=torch.float64) + 0.5
    # Act
    ok = torch.autograd.gradcheck(lambda p: mi(p, am)["mi"], (ph,), eps=1e-7)
    # Assert
    assert ok


@pytest.fixture(scope="module")
def phase_grad_by_edge_distance(mi):
    rng = np.random.default_rng(4)
    ph = torch.tensor(rng.uniform(-np.pi, np.pi, 20_000), dtype=torch.float64)
    ph = ph.reshape(1, 1, 1, 1, -1).requires_grad_(True)
    am = torch.tensor(1.0 + 0.5 * rng.random(20_000), dtype=torch.float64)
    mi(ph, am.reshape(1, 1, 1, 1, -1))["mi"].sum().backward()
    g = ph.grad.abs().flatten().numpy()
    d = np.min(np.abs(ph.detach().flatten().numpy()[:, None] - EDGES[None]), axis=1)
    near = g[d < 0.01].mean()
    far = g[d > 0.05].mean()
    print(
        f"\n[phase grad] mean|dMI/dphase| within 0.01 rad of an edge={near:.3e}, "
        f">0.05 rad from edges={far:.3e}, ratio far/near={far / near:.2e}"
    )
    return near, far


def test_phase_gradient_is_nonzero_near_bin_edges(phase_grad_by_edge_distance):
    # Arrange
    near, _ = phase_grad_by_edge_distance
    # Act
    nonzero = near > 0
    # Assert
    assert nonzero


def test_phase_gradient_far_from_edges_is_below_1pct_of_near(
    phase_grad_by_edge_distance,
):
    # Arrange
    near, far = phase_grad_by_edge_distance
    # Act
    ratio = far / near
    # Assert
    assert ratio < 1e-2


def test_end_to_end_input_gradient_is_finite_and_nonzero():
    # Arrange
    pac = PAC(
        seq_len=800,
        fs=400.0,
        pha_range_hz=(4.0, 8.0),
        amp_range_hz=(80.0, 120.0),
        pha_n_bands=1,
        amp_n_bands=1,
        n_perm=None,
        compile_mode=False,
    )
    x = torch.randn(1, 1, 800, requires_grad=True)
    # Act
    pac(x)["pac"].sum().backward()
    # Assert
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
