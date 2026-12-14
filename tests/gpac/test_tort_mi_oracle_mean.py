#!/usr/bin/env python3
"""``amp_aggregation="mean"`` against the independent Tort oracle.

Same signals, bands and thresholds as ``test_tort_mi_oracle.py`` (the default
"sum" path), plus tighter MI-magnitude bounds that only "mean" meets. Measured
values are printed (run with ``-s``).
"""

import numpy as np
import pytest
import torch
from gpac import PAC

from tests.gpac.tort_oracle import (
    FS,
    angular_error,
    coupled_signal,
    gpac_mi,
    preferred_phase,
    scipy_phase_amp,
    tort_distribution,
    tort_mi,
)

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
                s, _ = gpac_mi(ph, am)
                m, dist = gpac_mi(ph, am, amp_aggregation="mean")
                ref = tort_mi(ph, am)
                pp_ref = preferred_phase(tort_distribution(ph, am))
                pp = preferred_phase(dist)
                rows.append(
                    dict(
                        depth=depth,
                        tort=ref,
                        sum=s,
                        mean=m,
                        pp_vs_tort=angular_error(pp, pp_ref),
                        pp_vs_truth=angular_error(pp, phi),
                    )
                )
    err_sum = np.array([r["sum"] - r["tort"] for r in rows])
    err_mean = np.array([r["mean"] - r["tort"] for r in rows])
    print(
        f"\n[mean MI stage] n={len(rows)} MAE sum={np.abs(err_sum).mean():.3e} "
        f"mean={np.abs(err_mean).mean():.3e}; max|err| sum="
        f"{np.abs(err_sum).max():.3e} mean={np.abs(err_mean).max():.3e}"
    )
    return dict(rows=rows, err_sum=err_sum, err_mean=err_mean)


def test_mean_mi_stage_max_abs_error_vs_tort_below_5e4(mi_stage):
    # Arrange
    err = mi_stage["err_mean"]
    # Act
    worst = np.max(np.abs(err))
    # Assert
    assert worst < 5e-4


def test_mean_mi_stage_mae_is_10x_smaller_than_sum(mi_stage):
    # Arrange
    mae_sum = np.abs(mi_stage["err_sum"]).mean()
    # Act
    mae_mean = np.abs(mi_stage["err_mean"]).mean()
    # Assert
    assert mae_mean * 10 < mae_sum


def test_mean_mi_stage_relative_error_below_1pct_when_coupled(mi_stage):
    # Arrange
    rows = [r for r in mi_stage["rows"] if r["depth"] >= 0.25]
    # Act
    worst = max(abs(r["mean"] - r["tort"]) / r["tort"] for r in rows)
    # Assert
    assert worst < 0.01


def test_mean_mi_stage_preferred_phase_within_005_rad_of_tort(mi_stage):
    # Arrange
    rows = [r for r in mi_stage["rows"] if r["depth"] >= 0.25]
    # Act
    worst = max(r["pp_vs_tort"] for r in rows)
    # Assert
    assert worst < 0.05


def test_mean_mi_stage_preferred_phase_within_half_bin_of_planted(mi_stage):
    # Arrange
    rows = [r for r in mi_stage["rows"] if r["depth"] >= 0.25]
    # Act
    worst = max(r["pp_vs_truth"] for r in rows)
    # Assert
    assert worst < np.pi / 18


def test_mean_null_noise_within_1e4_of_tort():
    # Arrange
    rng = np.random.default_rng(1)
    diffs = []
    # Act
    for _ in range(5):
        x = rng.standard_normal(int(FS * 20))
        ph, _ = scipy_phase_amp(x, (4.5, 7.5))
        _, am = scipy_phase_amp(x, (87.5, 112.5))
        diffs.append(gpac_mi(ph, am, amp_aggregation="mean")[0] - tort_mi(ph, am))
    # Assert
    assert np.max(np.abs(diffs)) < 1e-4


def test_mean_empty_bins_give_finite_mi_near_tort():
    """Soft binning lets bins next to occupied ones borrow boundary samples, so
    with hard-empty bins "mean" is LOWER than Tort (0.226 vs 0.262 here)."""
    # Arrange
    rng = np.random.default_rng(3)
    ph = rng.uniform(-np.pi, 0.0, 10_000)
    am = 1.0 + 0.5 * np.cos(ph)
    # Act
    got, ref = gpac_mi(ph, am, amp_aggregation="mean")[0], tort_mi(ph, am)
    print(f"\n[mean empty bins] Tort={ref:.4f} gPAC mean={got:.4f}")
    # Assert
    assert np.isfinite(got) and abs(got - ref) < 0.05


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
        amp_aggregation="mean",
    )
    out = pac(torch.tensor(x, dtype=torch.float32).reshape(1, 1, -1))
    got = out["pac"].reshape(10, 10).numpy().astype(float)
    phases = [scipy_phase_amp(x, b)[0] for b in pac.pha_bands_hz.numpy()]
    amps = [scipy_phase_amp(x, b)[1] for b in pac.amp_bands_hz.numpy()]
    ref = np.array([[tort_mi(p, a) for a in amps] for p in phases])
    pk_got = np.unravel_index(np.argmax(got), got.shape)
    pk_ref = np.unravel_index(np.argmax(ref), ref.shape)
    print(
        f"\n[mean end-to-end {f_pha}/{f_amp} Hz] MAE={np.mean(np.abs(got - ref)):.3e} "
        f"peak MI gPAC={got.max():.4f} oracle={ref.max():.4f}"
    )
    return dict(out=out, got=got, ref=ref, pk_got=pk_got, pk_ref=pk_ref)


def test_mean_end_to_end_peak_cell_equals_oracle_peak_cell(end_to_end):
    # Arrange
    got, ref = end_to_end["pk_got"], end_to_end["pk_ref"]
    # Act
    same = tuple(got) == tuple(ref)
    # Assert
    assert same


def test_mean_end_to_end_peak_mi_within_5pct_of_oracle(end_to_end):
    # Arrange
    got, ref = end_to_end["got"].max(), end_to_end["ref"].max()
    # Act
    rel = abs(got - ref) / ref
    # Assert
    assert rel < 0.05


def test_mean_end_to_end_result_records_the_setting(end_to_end):
    # Arrange
    out = end_to_end["out"]
    # Act
    recorded = (out["amp_aggregation"], out["zero_channel"])
    # Assert
    assert recorded == ("mean", "as_is")


# EOF
