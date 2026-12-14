#!/usr/bin/env python3
"""Independent Tort et al. (2010) MI oracle and shared signal helpers.

The oracle is a plain NumPy/SciPy float64 implementation: hard phase bins (18,
edges linspace(-pi, pi, 19)), mean amplitude per bin, P = mean / sum(mean),
MI = (log N - H(P)) / log N. It shares no code with gPAC; only ``gpac_mi``
calls gPAC, to feed both sides the same phase/amplitude arrays.
"""

import numpy as np
import torch
from gpac.core._ModulationIndex import ModulationIndex
from scipy.signal import butter, filtfilt, hilbert

N_BINS = 18
FS = 400.0
BIN_WIDTH = 2 * np.pi / N_BINS
BIN_CENTRES = np.linspace(-np.pi, np.pi, N_BINS + 1)[:-1] + BIN_WIDTH / 2


# ----------------------------------------------------------------------------
# Independent oracle (float64, hard bins, bin means)
# ----------------------------------------------------------------------------
def tort_distribution(phase, amp, n_bins=N_BINS):
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    means = np.zeros(n_bins)
    for j in range(n_bins):
        sel = idx == j
        if sel.any():
            means[j] = amp[sel].mean()
    total = means.sum()
    return means / total if total > 0 else np.full(n_bins, np.nan)


def tort_mi(phase, amp, n_bins=N_BINS):
    p = tort_distribution(phase, amp, n_bins)
    if np.isnan(p).any():
        return np.nan
    nz = p > 0
    h = -(p[nz] * np.log(p[nz])).sum()
    return (np.log(n_bins) - h) / np.log(n_bins)


def hard_sum_mi(phase, amp, n_bins=N_BINS):
    """Hard bins but bin SUMS (gPAC's aggregation): isolates the occupancy term."""
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    sums = np.bincount(idx, weights=amp, minlength=n_bins)
    p = sums / sums.sum()
    nz = p > 0
    return (np.log(n_bins) + (p[nz] * np.log(p[nz])).sum()) / np.log(n_bins)


def scipy_phase_amp(x, band, fs=FS, order=4):
    b, a = butter(order, [band[0] / (fs / 2), band[1] / (fs / 2)], btype="band")
    analytic = hilbert(filtfilt(b, a, x))
    return np.angle(analytic), np.abs(analytic)


def gpac_mi(phase, amp, temperature=0.01, amp_aggregation="sum"):
    mi = ModulationIndex(
        n_bins=N_BINS, temperature=temperature, amp_aggregation=amp_aggregation
    )
    ph = torch.as_tensor(phase, dtype=torch.float32).reshape(1, 1, 1, 1, -1)
    am = torch.as_tensor(amp, dtype=torch.float32).reshape(1, 1, 1, 1, -1)
    out = mi(ph, am, compute_distributions=True)
    return out["mi"].item(), out["amplitude_distributions"].reshape(-1).numpy()


def preferred_phase(dist):
    """Circular mean of the bin centres weighted by the distribution."""
    return float(np.angle(np.sum(dist * np.exp(1j * BIN_CENTRES))))


def angular_error(a, b):
    return float(abs(np.angle(np.exp(1j * (a - b)))))


def coupled_signal(
    depth, f_pha=6.0, f_amp=100.0, phi=0.0, dur=20.0, noise=0.1, seed=0, fs=FS
):
    """f_amp carrier whose envelope peaks where the f_pha phase equals phi.

    For x = cos(2 pi f t) the Hilbert phase is 2 pi f t, and the envelope
    1 + depth * cos(2 pi f_pha t - phi) peaks at that phase = phi.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    slow = np.cos(2 * np.pi * f_pha * t)
    env = 1.0 + depth * np.cos(2 * np.pi * f_pha * t - phi)
    fast = 0.3 * env * np.sin(2 * np.pi * f_amp * t)
    return slow + fast + noise * rng.standard_normal(t.size)


# EOF
