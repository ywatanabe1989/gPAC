#!/usr/bin/env python3
"""Oracle tests: gPAC's modulation index against an independent Tort MI.

The oracle (``tort_oracle.py``) is a plain NumPy/SciPy float64 implementation
of Tort et al. (2010): hard phase bins (18, edges linspace(-pi, pi, 19)), mean
amplitude per bin, P = mean / sum(mean), MI = (log N - H(P)) / log N. It shares
no code with gPAC.

Levels tested separately:

* MI stage: gPAC's ``ModulationIndex`` and the oracle receive the SAME phase and
  amplitude arrays, so any difference comes from the MI definition/numerics.
* End to end: ``gpac.PAC`` on raw signals vs an independent SciPy pipeline
  (Butterworth filtfilt + scipy.signal.hilbert + Tort MI) on the same bands.
* Surrogate z: ``test_tort_mi_oracle_surrogate_z.py``.
* ``amp_aggregation='mean'``: ``test_tort_mi_oracle_mean.py``.

Thresholds are regression bounds around the values measured when these tests
were written; the measured numbers are printed (run with ``-s``).
"""

import numpy as np
import pytest
import torch
from gpac import PAC

from tests.gpac.tort_oracle import (
    BIN_WIDTH,
    FS,
    angular_error,
    coupled_signal,
    gpac_mi,
    hard_sum_mi,
    preferred_phase,
    scipy_phase_amp,
    tort_distribution,
    tort_mi,
)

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


SUM_XFAIL = pytest.mark.xfail(
    strict=True,
    reason=(
        "amp_aggregation='sum' (default) sums amplitude per phase bin instead of "
        "averaging it (Tort 2010 uses the bin mean), so non-uniform phase "
        "occupancy alone yields MI > 0. amp_aggregation='mean' fixes this."
    ),
)


@pytest.mark.parametrize(
    "amp_aggregation", [pytest.param("sum", marks=SUM_XFAIL), "mean"]
)
def test_constant_amplitude_nonuniform_occupancy_matches_tort_zero(amp_aggregation):
    # Arrange
    ph, am = _nonuniform_occupancy()
    # Act
    got = gpac_mi(ph, am, amp_aggregation=amp_aggregation)[0]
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
