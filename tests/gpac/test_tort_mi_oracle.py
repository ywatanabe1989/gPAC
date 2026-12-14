#!/usr/bin/env python3
"""Oracle tests: gPAC's modulation index against an independent Tort MI.

The oracle is a plain NumPy/SciPy float64 implementation of Tort et al. (2010):
hard phase bins (18, edges linspace(-pi, pi, 19)), mean amplitude per bin,
P = mean / sum(mean), MI = (log N - H(P)) / log N. It shares no code with gPAC.

Levels tested separately:

* MI stage: gPAC's ``ModulationIndex`` and the oracle receive the SAME phase and
  amplitude arrays, so any difference comes from the MI definition/numerics.
* End to end: ``gpac.PAC`` on raw signals vs an independent SciPy pipeline
  (Butterworth filtfilt + scipy.signal.hilbert + Tort MI) on the same bands.
* Surrogate z: tested apart from raw MI, with the cut points reproduced.

Thresholds are regression bounds around the values measured when these tests
were written; the measured numbers are printed (run with ``-s``).
"""

import numpy as np
import pytest
import torch
from gpac import PAC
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


def gpac_mi(phase, amp, temperature=0.01):
    mi = ModulationIndex(n_bins=N_BINS, temperature=temperature)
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


# ----------------------------------------------------------------------------
# MI stage: identical phase/amplitude inputs
# ----------------------------------------------------------------------------
DEPTHS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
PHIS = [-2.5, -1.0, 0.0, 1.2, 2.8]
FREQS = [(4.0, 80.0), (6.0, 100.0), (10.0, 150.0)]


@pytest.fixture(scope="module")
def mi_stage():
    rows = []
    for depth in DEPTHS:
        for phi in PHIS:
            for f_pha, f_amp in FREQS:
                x = coupled_signal(depth, f_pha, f_amp, phi, seed=len(rows))
                ph, _ = scipy_phase_amp(x, (0.75 * f_pha, 1.25 * f_pha))
                _, am = scipy_phase_amp(x, (0.875 * f_amp, 1.125 * f_amp))
                got, dist = gpac_mi(ph, am)
                rows.append(
                    dict(
                        depth=depth,
                        phi=phi,
                        cond=(phi, f_pha, f_amp),
                        tort=tort_mi(ph, am),
                        gpac=got,
                        hard_sum=hard_sum_mi(ph, am),
                        pp_tort=preferred_phase(tort_distribution(ph, am)),
                        pp_gpac=preferred_phase(dist),
                    )
                )
    err = np.array([r["gpac"] - r["tort"] for r in rows])
    coupled = [r for r in rows if r["depth"] >= 0.25]
    rel = np.array([abs(r["gpac"] - r["tort"]) / r["tort"] for r in coupled])
    pp_vs_tort = np.array([angular_error(r["pp_gpac"], r["pp_tort"]) for r in coupled])
    pp_vs_truth = np.array([angular_error(r["pp_gpac"], r["phi"]) for r in coupled])
    pp_tort_truth = np.array([angular_error(r["pp_tort"], r["phi"]) for r in coupled])
    print(
        f"\n[MI stage] n={err.size} MAE={np.mean(np.abs(err)):.3e} "
        f"max|err|={np.max(np.abs(err)):.3e} mean signed={np.mean(err):+.3e} "
        f"max rel (depth>=0.25)={rel.max():.2%} "
        f"pref-phase |gPAC-Tort| max={pp_vs_tort.max():.4f} rad, "
        f"|gPAC-truth| max={pp_vs_truth.max():.4f} rad, "
        f"|Tort-truth| max={pp_tort_truth.max():.4f} rad"
    )
    occ = np.array([r["hard_sum"] - r["tort"] for r in rows])
    soft = np.array([r["gpac"] - r["hard_sum"] for r in rows])
    print(
        f"[MI stage decomposition] sum-vs-mean (occupancy) term mean={occ.mean():+.3e} "
        f"max|.|={np.max(np.abs(occ)):.3e}; soft-vs-hard binning term "
        f"mean={soft.mean():+.3e} max|.|={np.max(np.abs(soft)):.3e}"
    )
    for depth in DEPTHS:
        sub = [r for r in rows if r["depth"] == depth]
        e = np.array([r["gpac"] - r["tort"] for r in sub])
        rr = np.array([abs(r["gpac"] - r["tort"]) / r["tort"] for r in sub])
        worst = sub[int(np.argmax(rr))]
        print(
            f"[MI stage depth={depth}] mean Tort={np.mean([r['tort'] for r in sub]):.4f} "
            f"MAE={np.mean(np.abs(e)):.2e} max rel={rr.max():.1%} at {worst['cond']}"
        )
    return dict(
        rows=rows,
        err=err,
        rel=rel,
        pp_vs_tort=pp_vs_tort,
        pp_vs_truth=pp_vs_truth,
    )


def test_mi_stage_max_abs_error_vs_tort_below_3e3(mi_stage):
    # Arrange
    err = mi_stage["err"]
    # Act
    max_abs = np.max(np.abs(err))
    # Assert
    assert max_abs < 3e-3


def test_mi_stage_relative_error_vs_tort_below_5pct_for_strong_coupling(mi_stage):
    # Arrange
    rows = [r for r in mi_stage["rows"] if r["depth"] >= 0.75]
    # Act
    worst = max(abs(r["gpac"] - r["tort"]) / r["tort"] for r in rows)
    # Assert
    assert worst < 0.05


def test_mi_stage_gpac_is_biased_upward_vs_tort_on_average(mi_stage):
    """Documents the systematic offset (bin sums, not means): mean err > 0."""
    # Arrange
    err = mi_stage["err"]
    # Act
    mean_signed = err.mean()
    # Assert
    assert mean_signed > 0


def test_mi_stage_gpac_increases_with_depth_in_every_condition(mi_stage):
    # Arrange
    by_cond = {}
    for r in mi_stage["rows"]:
        by_cond.setdefault(r["cond"], []).append((r["depth"], r["gpac"]))
    # Act
    monotonic = [
        np.all(np.diff([v for _, v in sorted(rows)]) > 0) for rows in by_cond.values()
    ]
    # Assert
    assert all(monotonic)


def test_mi_stage_preferred_phase_within_005_rad_of_tort(mi_stage):
    # Arrange
    errs = mi_stage["pp_vs_tort"]
    # Act
    worst = errs.max()
    # Assert
    assert worst < 0.05


def test_mi_stage_preferred_phase_within_half_bin_of_planted_phase(mi_stage):
    # Arrange
    errs = mi_stage["pp_vs_truth"]
    # Act
    worst = errs.max()
    # Assert
    assert worst < BIN_WIDTH / 2


@pytest.fixture(scope="module")
def null_noise():
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(20):
        x = rng.standard_normal(int(FS * 20))
        ph, _ = scipy_phase_amp(x, (4.5, 7.5))
        _, am = scipy_phase_amp(x, (87.5, 112.5))
        rows.append((tort_mi(ph, am), gpac_mi(ph, am)[0]))
    rows = np.array(rows)
    diff = rows[:, 1] - rows[:, 0]
    print(
        f"\n[null noise, 20 s] Tort mean={rows[:, 0].mean():.3e} "
        f"gPAC mean={rows[:, 1].mean():.3e} MAE={np.mean(np.abs(diff)):.3e} "
        f"max|err|={np.max(np.abs(diff)):.3e}"
    )
    return rows


def test_null_noise_gpac_mi_stays_below_2e3(null_noise):
    # Arrange
    gpac_values = null_noise[:, 1]
    # Act
    worst = gpac_values.max()
    # Assert
    assert worst < 2e-3


def test_null_noise_gpac_minus_tort_below_2e3(null_noise):
    # Arrange
    diff = null_noise[:, 1] - null_noise[:, 0]
    # Act
    worst = np.max(np.abs(diff))
    # Assert
    assert worst < 2e-3


def test_constant_amplitude_uniform_phase_gives_zero_mi():
    # Arrange
    ph = np.linspace(-np.pi, np.pi, 36_000, endpoint=False)
    am = np.ones_like(ph)
    # Act
    got = gpac_mi(ph, am)[0]
    # Assert
    assert got == pytest.approx(0.0, abs=1e-5)


def _nonuniform_occupancy():
    rng = np.random.default_rng(2)
    ph = np.concatenate(
        [rng.uniform(-np.pi, np.pi, 5_000), rng.uniform(0.0, 1.0, 5_000)]
    )
    return ph, np.ones_like(ph)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "gPAC sums amplitude per phase bin instead of averaging it (Tort 2010 uses "
        "the bin mean), so non-uniform phase occupancy alone yields MI > 0."
    ),
)
def test_constant_amplitude_nonuniform_occupancy_matches_tort_zero():
    # Arrange
    ph, am = _nonuniform_occupancy()
    # Act
    got = gpac_mi(ph, am)[0]
    # Assert
    assert got == pytest.approx(tort_mi(ph, am), abs=1e-3)


def test_constant_amplitude_nonuniform_occupancy_bias_exceeds_01():
    # Arrange
    ph, am = _nonuniform_occupancy()
    # Act
    got = gpac_mi(ph, am)[0]
    print(f"\n[occupancy bias] Tort={tort_mi(ph, am):.2e} gPAC={got:.4f}")
    # Assert
    assert got > 0.1


@pytest.fixture(scope="module")
def empty_bins():
    rng = np.random.default_rng(3)
    ph = rng.uniform(-np.pi, 0.0, 10_000)  # 9 of 18 bins empty
    am = 1.0 + 0.5 * np.cos(ph)
    ref, got = tort_mi(ph, am), gpac_mi(ph, am)[0]
    print(f"\n[empty bins] Tort={ref:.4f} gPAC={got:.4f} diff={got - ref:+.2e}")
    return ref, got


def test_empty_bins_give_finite_mi(empty_bins):
    # Arrange
    _, got = empty_bins
    # Act
    finite = np.isfinite(got)
    # Assert
    assert finite


def test_empty_bins_gpac_within_1e2_of_tort(empty_bins):
    # Arrange
    ref, got = empty_bins
    # Act
    diff = abs(got - ref)
    # Assert
    assert diff < 1e-2


# ----------------------------------------------------------------------------
# End to end: gpac.PAC vs an independent SciPy pipeline on the same bands
# ----------------------------------------------------------------------------
E2E_CASES = [(6.0, 100.0, 0.0), (10.0, 140.0, 1.5), (4.0, 80.0, -2.0)]


@pytest.fixture(scope="module", params=E2E_CASES, ids=lambda c: f"{c[0]}Hz-{c[1]}Hz")
def end_to_end(request):
    f_pha, f_amp, phi = request.param
    x = coupled_signal(0.8, f_pha, f_amp, phi, dur=20.0, seed=7)
    pac = PAC(
        seq_len=x.size,
        fs=FS,
        pha_range_hz=(2.0, 20.0),
        amp_range_hz=(60.0, 180.0),
        pha_n_bands=10,
        amp_n_bands=10,
        compile_mode=False,
    )
    got = pac(torch.tensor(x, dtype=torch.float32).reshape(1, 1, -1))["pac"]
    got = got.reshape(10, 10).numpy().astype(float)
    pha_bands = pac.pha_bands_hz.numpy().astype(float)
    amp_bands = pac.amp_bands_hz.numpy().astype(float)
    phases = [scipy_phase_amp(x, b)[0] for b in pha_bands]
    amps = [scipy_phase_amp(x, b)[1] for b in amp_bands]
    ref = np.array([[tort_mi(p, a) for a in amps] for p in phases])
    r = np.corrcoef(got.ravel(), ref.ravel())[0, 1]
    pk_got = np.unravel_index(np.argmax(got), got.shape)
    pk_ref = np.unravel_index(np.argmax(ref), ref.shape)
    print(
        f"\n[end-to-end {f_pha}/{f_amp} Hz] MAE={np.mean(np.abs(got - ref)):.3e} "
        f"max|err|={np.max(np.abs(got - ref)):.3e} Pearson r={r:.4f} "
        f"peak gPAC={tuple(map(int, pk_got))} oracle={tuple(map(int, pk_ref))} "
        f"peak MI gPAC={got.max():.4f} oracle={ref.max():.4f}"
    )
    return dict(
        f_pha=f_pha,
        f_amp=f_amp,
        r=r,
        pk_got=pk_got,
        pk_ref=pk_ref,
        pha_bands=pha_bands,
        amp_bands=amp_bands,
        got=got,
        ref=ref,
    )


def test_end_to_end_peak_cell_equals_oracle_peak_cell(end_to_end):
    # Arrange
    got, ref = end_to_end["pk_got"], end_to_end["pk_ref"]
    # Act
    same = tuple(got) == tuple(ref)
    # Assert
    assert same


def test_end_to_end_peak_phase_band_contains_planted_frequency(end_to_end):
    # Arrange
    lo, hi = end_to_end["pha_bands"][end_to_end["pk_got"][0]]
    # Act
    inside = lo <= end_to_end["f_pha"] <= hi
    # Assert
    assert inside


def test_end_to_end_peak_amplitude_band_contains_planted_frequency(end_to_end):
    # Arrange
    lo, hi = end_to_end["amp_bands"][end_to_end["pk_got"][1]]
    # Act
    inside = lo <= end_to_end["f_amp"] <= hi
    # Assert
    assert inside


def test_end_to_end_peak_mi_within_5pct_of_oracle(end_to_end):
    # Arrange
    got, ref = end_to_end["got"].max(), end_to_end["ref"].max()
    # Act
    rel = abs(got - ref) / ref
    # Assert
    assert rel < 0.05


def test_end_to_end_comodulogram_correlation_above_075(end_to_end):
    # Arrange
    r = end_to_end["r"]
    # Act
    ok = r > 0.75
    # Assert
    assert ok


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
