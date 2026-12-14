#!/usr/bin/env python3
"""Surrogate z of gPAC's ModulationIndex vs the Tort oracle, cut points reproduced.

Split from ``test_tort_mi_oracle.py``; same thresholds and fixtures.
"""

import numpy as np
import pytest
import torch
from gpac.core._ModulationIndex import ModulationIndex
from scipy.signal import butter, filtfilt, hilbert

from tests.gpac.tort_oracle import (
    FS,
    N_BINS,
    coupled_signal,
    gpac_mi,
    scipy_phase_amp,
    tort_mi,
)


# ----------------------------------------------------------------------------
# Surrogate z, tested separately from raw MI
# ----------------------------------------------------------------------------
def _cut_points(n_perm, time, chunk, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    out = []
    for start in range(0, n_perm, chunk):
        n = min(chunk, n_perm - start)
        out.extend(int(c) for c in torch.randint(1, time, (n,), generator=g))
    return out


Z_DEPTHS = [0.0, 0.1, 0.2, 0.4, 0.8]


def noise_coupled_signal(depth, phi=0.0, dur=10.0, seed=0, fs=FS):
    """Non-periodic coupling: a 6 Hz narrow-band noise rhythm modulates 100 Hz.

    Circular-shift surrogates only break coupling when the phase signal is not
    strictly periodic, so the surrogate tests use this generator.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    b, a = butter(4, [4.5 / (fs / 2), 7.5 / (fs / 2)], btype="band")
    slow = filtfilt(b, a, rng.standard_normal(t.size))
    slow /= slow.std()
    theta = np.angle(hilbert(slow))
    env = 1.0 + depth * np.cos(theta - phi)
    fast = 0.3 * env * np.sin(2 * np.pi * 100.0 * t)
    return slow + fast + 0.1 * rng.standard_normal(t.size)


def _z_case(x, n_perm=200, chunk=20, seed=42):
    ph, _ = scipy_phase_amp(x, (4.5, 7.5))
    _, am = scipy_phase_amp(x, (87.5, 112.5))
    mi = ModulationIndex(n_bins=N_BINS, temperature=0.01)
    pht = torch.tensor(ph, dtype=torch.float32).reshape(1, 1, 1, 1, -1)
    amt = torch.tensor(am, dtype=torch.float32).reshape(1, 1, 1, 1, -1)
    mi0 = mi(pht, amt)["mi"]
    g = torch.Generator()
    g.manual_seed(seed)
    res = mi.compute_surrogates(
        pht, amt, n_perm=n_perm, chunk_size=chunk, pac_values=mi0, generator=g
    )
    cuts = _cut_points(n_perm, ph.size, chunk, seed)
    s = np.array([gpac_mi(ph, np.roll(am, -c))[0] for c in cuts])
    s_t = np.array([tort_mi(ph, np.roll(am, -c)) for c in cuts])
    return dict(
        z=res["pac_z"].item(),
        z_formula=(mi0.item() - s.mean()) / (np.sqrt(s.var() + 1e-10) + 1e-10),
        z_plain=(mi0.item() - s.mean()) / s.std(),
        z_tort=(tort_mi(ph, am) - s_t.mean()) / s_t.std(),
        sd=s.std(),
    )


@pytest.fixture(scope="module")
def surrogate_z():
    """gPAC z vs oracle z computed from the same 200 cut points.

    Oracle variants: gPAC MI with gPAC's z formula (incl. its SD floor
    sqrt(var + 1e-10)), gPAC MI with the plain population SD, and Tort MI.
    """
    rows = []
    for k, depth in enumerate(Z_DEPTHS):
        r = _z_case(noise_coupled_signal(depth, seed=20 + k))
        r["depth"] = depth
        rows.append(r)
        print(
            f"\n[z] depth={depth} surrogate SD={r['sd']:.2e} z_gPAC={r['z']:.3f} "
            f"oracle(gPAC MI, gPAC formula)={r['z_formula']:.3f} "
            f"oracle(gPAC MI, plain SD)={r['z_plain']:.3f} "
            f"oracle(Tort)={r['z_tort']:.3f}"
        )
    return rows


def test_surrogate_z_equals_oracle_with_same_cuts_and_formula(surrogate_z):
    # Arrange
    diffs = [
        abs(r["z"] - r["z_formula"]) / max(1.0, abs(r["z_formula"]))
        for r in surrogate_z
    ]
    # Act
    worst = max(diffs)
    print(f"\n[z] max relative |z_gPAC - z_oracle| = {worst:.2e}")
    # Assert
    assert worst < 2e-2


def test_surrogate_z_exceeds_3_whenever_coupling_is_planted(surrogate_z):
    # Arrange
    zs = [r["z"] for r in surrogate_z if r["depth"] > 0]
    # Act
    weakest = min(zs)
    # Assert
    assert weakest > 3.0


def test_surrogate_z_is_within_2_without_coupling(surrogate_z):
    # Arrange
    z0 = [r["z"] for r in surrogate_z if r["depth"] == 0][0]
    # Act
    inside = abs(z0) < 2.0
    # Assert
    assert inside


def test_surrogate_z_detection_agrees_with_tort_z(surrogate_z):
    """Same significant/non-significant call (z > 1.96) as the Tort oracle."""
    # Arrange
    rows = surrogate_z
    # Act
    agree = [(r["z"] > 1.96) == (r["z_tort"] > 1.96) for r in rows]
    # Assert
    assert all(agree)


@pytest.fixture(scope="module")
def tiny_surrogate_sd():
    """Strictly periodic, uncoupled 10 s signal: surrogate SD ~4e-6 < 1e-5."""
    r = _z_case(coupled_signal(0.0, 6.0, 100.0, 0.0, dur=10.0, seed=10))
    print(
        f"\n[z SD floor] surrogate SD={r['sd']:.2e} z_gPAC={r['z']:.3f} "
        f"z with plain SD={r['z_plain']:.3f}"
    )
    return r


def test_surrogate_sd_is_below_floor_in_tiny_sd_case(tiny_surrogate_sd):
    # Arrange
    sd = tiny_surrogate_sd["sd"]
    # Act
    below = sd < 1e-5
    # Assert
    assert below


def test_surrogate_sd_floor_deflates_abs_z(tiny_surrogate_sd):
    """sqrt(var + 1e-10) floors the SD at 1e-5, so |z| shrinks when SD < 1e-5."""
    # Arrange
    r = tiny_surrogate_sd
    # Act
    ratio = abs(r["z"]) / abs(r["z_plain"])
    # Assert
    assert ratio < 0.5
