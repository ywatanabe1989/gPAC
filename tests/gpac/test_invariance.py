#!/usr/bin/env python3
"""Invariance and edge-case tests for gpac.PAC (reviewer item G2).

Covers CPU vs GPU, float32 vs float64, surrogate chunk size, batch size,
seed reproducibility, zero-SD / all-zero input, NaN input, and the null
false-positive rate of the surrogate z at 200 surrogates. Measured numbers
are printed (run with ``-s``).
"""

import numpy as np
import pytest
import torch
from gpac import PAC
from gpac.core._ModulationIndex import ModulationIndex

SEQ = 2_000
FS = 400.0


def make_pac(**kw):
    cfg = dict(
        seq_len=SEQ,
        fs=FS,
        pha_range_hz=(4.0, 8.0),
        amp_range_hz=(80.0, 120.0),
        pha_n_bands=2,
        amp_n_bands=2,
        n_perm=200,
        compile_mode=False,
    )
    cfg.update(kw)
    return PAC(**cfg)


@pytest.fixture(scope="module")
def x():
    rng = np.random.default_rng(0)
    return torch.tensor(rng.standard_normal((3, 4, SEQ)), dtype=torch.float32)


@pytest.fixture(scope="module")
def reference(x):
    return make_pac()(x)


# ----------------------------------------------------------------------------
# Device
# ----------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cpu_and_gpu_raw_mi_agree(x, reference):
    # Arrange
    pac = make_pac(device_ids=[0])
    # Act
    gpu = pac(x.cuda())["pac"].cpu()
    # Assert
    assert torch.allclose(gpu, reference["pac"], atol=1e-5, rtol=1e-4)


# ----------------------------------------------------------------------------
# Precision
# ----------------------------------------------------------------------------
def test_float64_input_is_rejected_not_silently_downcast(x):
    """PAC computes in float32 only; float64 input currently raises."""
    # Arrange
    pac = make_pac()
    # Act
    call = lambda: pac(x.double())
    # Assert
    with pytest.raises(RuntimeError):
        call()


@pytest.fixture(scope="module")
def mi_precision():
    rng = np.random.default_rng(4)
    ph = rng.uniform(-np.pi, np.pi, (1, 2, 3, 1, 24_000))
    am = 1.0 + 0.3 * np.cos(ph[:, :, :1]) + 0.1 * rng.standard_normal(ph.shape)
    mi = ModulationIndex()
    m32 = mi(
        torch.tensor(ph, dtype=torch.float32), torch.tensor(am, dtype=torch.float32)
    )
    m64 = mi(torch.tensor(ph), torch.tensor(am))
    diff = (m32["mi"].double() - m64["mi"].double()).abs()
    rel = diff / m64["mi"].double().abs()
    print(
        f"\n[precision] MI float32 vs float64 inputs: max|diff|={diff.max():.2e} "
        f"max rel={rel.max():.2e} (MI range {m64['mi'].min():.3e}..{m64['mi'].max():.3e})"
    )
    return diff.max().item()


def test_mi_float32_vs_float64_absolute_difference_below_1e6(mi_precision):
    """float32 rounding is ~1e-7 absolute, i.e. large RELATIVE to null-sized MI
    (~1e-5..1e-4 for 60 s windows) but far below coupled MI values."""
    # Arrange
    worst = mi_precision
    # Act
    ok = worst < 1e-6
    # Assert
    assert ok


# ----------------------------------------------------------------------------
# Chunk / batch size
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("chunk", [1, 7, 200])
def test_surrogate_z_independent_of_surrogate_chunk_size_on_cpu(x, reference, chunk):
    # Arrange
    pac = make_pac(surrogate_chunk_size=chunk)
    # Act
    z = pac(x)["pac_z"]
    # Assert
    assert torch.equal(z, reference["pac_z"])


def test_raw_mi_of_a_window_independent_of_batch_size(x, reference):
    # Arrange
    pac = make_pac()
    # Act
    alone = pac(x[1:2])["pac"][0]
    # Assert
    assert torch.allclose(alone, reference["pac"][1], atol=1e-7)


def test_surrogate_z_of_a_window_independent_of_batch_size(x, reference):
    """All windows in a call share the cut points, so z does not depend on batch."""
    # Arrange
    pac = make_pac()
    # Act
    alone = pac(x[1:2])["pac_z"][0]
    # Assert
    assert torch.allclose(alone, reference["pac_z"][1], atol=1e-5)


# ----------------------------------------------------------------------------
# Seeds
# ----------------------------------------------------------------------------
def test_same_seed_fresh_instances_give_identical_z(x, reference):
    # Arrange
    pac = make_pac(random_seed=42)
    # Act
    z = pac(x)["pac_z"]
    # Assert
    assert torch.equal(z, reference["pac_z"])


def test_different_seed_changes_z(x, reference):
    # Arrange
    pac = make_pac(random_seed=7)
    # Act
    z = pac(x)["pac_z"]
    # Assert
    assert not torch.equal(z, reference["pac_z"])


def test_different_seed_leaves_raw_mi_unchanged(x, reference):
    # Arrange
    pac = make_pac(random_seed=7)
    # Act
    mi = pac(x)["pac"]
    # Assert
    assert torch.equal(mi, reference["pac"])


def test_repeated_calls_on_cpu_draw_new_cut_points(x):
    """On CPU the generator advances between calls; on CUDA it is re-seeded per
    call (see PAC._compute_surrogates_vectorized), so repeated GPU calls repeat
    the same cut points. Documented device asymmetry."""
    # Arrange
    pac = make_pac()
    first = pac(x)["pac_z"]
    # Act
    second = pac(x)["pac_z"]
    # Assert
    assert not torch.equal(first, second)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_repeated_calls_on_gpu_reuse_cut_points(x):
    # Arrange
    pac = make_pac(device_ids=[0])
    first = pac(x.cuda())["pac_z"]
    # Act
    second = pac(x.cuda())["pac_z"]
    # Assert
    assert torch.equal(first, second)


# ----------------------------------------------------------------------------
# Zero SD / all-zero input / NaN
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def zero_input():
    out = make_pac()(torch.zeros(1, 2, SEQ))
    print(
        f"\n[zero input] MI={out['pac'].flatten().tolist()} "
        f"z={out['pac_z'].flatten().tolist()}"
    )
    return out


def test_all_zero_channel_gives_mi_of_one(zero_input):
    """A flat (e.g. NaN-filled-with-0) channel yields MI = 1, not 0: every bin
    sum is 0, gets clamped to 1e-10 and normalised to a uniform-looking but
    epsilon-dominated distribution. Documented, not desired."""
    # Arrange
    mi = zero_input["pac"]
    # Act
    ones = torch.allclose(mi, torch.ones_like(mi), atol=1e-6)
    # Assert
    assert ones


def test_all_zero_channel_gives_finite_zero_z(zero_input):
    """Surrogate SD is 0; the SD floor sqrt(0 + 1e-10) keeps z finite (= 0)."""
    # Arrange
    z = zero_input["pac_z"]
    # Act
    zeros = torch.equal(z, torch.zeros_like(z))
    # Assert
    assert zeros


def test_nan_sample_propagates_to_that_channel_only(x):
    """There is no missing-data mask: one NaN sample makes that channel NaN."""
    # Arrange
    xn = x[:1].clone()
    xn[0, 0, 100] = float("nan")
    # Act
    out = make_pac()(xn)["pac"]
    # Assert
    assert torch.isnan(out[0, 0]).all() and not torch.isnan(out[0, 1:]).any()


# ----------------------------------------------------------------------------
# Null false-positive rate and z stability at 200 surrogates
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def null_z():
    rng = np.random.default_rng(1)
    xn = torch.tensor(rng.standard_normal((100, 2, SEQ)), dtype=torch.float32)
    z = make_pac()(xn)["pac_z"].flatten().numpy()
    seeds = np.stack(
        [make_pac(random_seed=s)(xn[:10])["pac_z"].flatten().numpy() for s in range(5)]
    )
    out = dict(
        z=z,
        fp_1645=float((z > 1.645).mean()),
        fp_196=float((z > 1.96).mean()),
        seed_sd=seeds.std(0),
    )
    print(
        f"\n[null, white noise, {SEQ / FS:.0f} s, n_z={z.size}] z mean={z.mean():.3f} "
        f"sd={z.std():.3f} P(z>1.645)={out['fp_1645']:.4f} (nominal 0.05) "
        f"P(z>1.96)={out['fp_196']:.4f} (nominal 0.025); z SD across 5 seeds: "
        f"mean={out['seed_sd'].mean():.3f} max={out['seed_sd'].max():.3f}"
    )
    return out


def test_null_false_positive_rate_at_z_1645_not_above_nominal(null_z):
    """One-sided z > 1.645 under the null: binomial 99.9% upper bound for
    p = 0.05, n = 800 is ~0.075; the measured rate must not exceed it."""
    # Arrange
    rate = null_z["fp_1645"]
    # Act
    ok = rate <= 0.075
    # Assert
    assert ok


def test_null_z_is_not_standard_normal(null_z):
    """Documented: under the null the z-scores are shifted below 0, so z is not
    an N(0, 1) statistic and the test is conservative."""
    # Arrange
    z = null_z["z"]
    # Act
    mean = z.mean()
    # Assert
    assert mean < -0.2


def test_z_seed_to_seed_sd_below_02(null_z):
    # Arrange
    sd = null_z["seed_sd"]
    # Act
    worst = sd.max()
    # Assert
    assert worst < 0.2
