#!/usr/bin/env python3
"""Opt-in MI options: ``amp_aggregation`` and ``zero_channel``.

The default path is checked against ``fixtures/default_outputs.npz``, produced
by ``fixtures/generate_default_outputs.py`` BEFORE these options existed.
"""

import numpy as np
import pytest
import torch
from gpac import PAC
from gpac.core._ModulationIndex import ModulationIndex

from tests.gpac.fixtures.generate_default_outputs import (
    FIXTURE,
    compute_outputs,
    make_phase_amplitude,
    make_signal,
    pac_kwargs,
)

FIXTURE_KEYS = sorted(np.load(FIXTURE).files)
DEFAULT = {}
EXPLICIT_DEFAULT = {"amp_aggregation": "sum", "zero_channel": "as_is"}
MEAN = {"amp_aggregation": "mean", "zero_channel": "as_is"}
SUM_NAN = {"amp_aggregation": "sum", "zero_channel": "nan"}
MEAN_NAN = {"amp_aggregation": "mean", "zero_channel": "nan"}
NAN_SETS = [SUM_NAN, MEAN_NAN]
# In the fixture inputs, PAC window [batch 1, channel 1] and ModulationIndex
# amplitude channel 1 are all zero.
PAC_KEYS = ["pac", "pac_z", "pac_amplitude_distributions"]
MI_KEYS = ["mi", "mi_amplitude_distributions", "mi_surrogates", "mi_pac_z"]


@pytest.fixture(scope="module")
def outputs():
    sets = [DEFAULT, EXPLICIT_DEFAULT, MEAN, SUM_NAN, MEAN_NAN]
    return {str(opts): compute_outputs(**opts) for opts in sets}


# --- default unchanged ------------------------------------------------------
@pytest.mark.parametrize("key", FIXTURE_KEYS)
def test_default_outputs_equal_pre_change_fixture(outputs, key):
    """Bit-identical where the fixture was written; the tolerance only absorbs
    float differences between torch builds. z = (MI - mean) / SD divides by a
    surrogate SD of ~1e-3 (10 short permutations), so it amplifies those
    ~1e-6 MI differences to ~1e-3 (measured 2e-3 on a CI runner)."""
    # Arrange
    expected = np.load(FIXTURE)[key]
    atol = 1e-2 if key.endswith("_z") else 1e-6
    # Act
    got = outputs[str(DEFAULT)][key]
    # Assert
    assert np.allclose(got, expected, rtol=1e-5, atol=atol)


@pytest.mark.parametrize("key", FIXTURE_KEYS)
def test_explicit_defaults_are_bit_identical_to_implicit(outputs, key):
    # Arrange
    implicit = outputs[str(DEFAULT)][key]
    # Act
    explicit = outputs[str(EXPLICIT_DEFAULT)][key]
    # Assert
    assert explicit.tobytes() == implicit.tobytes()


def test_default_dropout_channel_gives_mi_one(outputs):
    # Arrange
    out = outputs[str(DEFAULT)]
    # Act
    pac = out["pac"][1, 1]
    # Assert
    assert np.allclose(pac, 1.0, atol=1e-4)


def test_default_dropout_channel_gives_z_zero(outputs):
    # Arrange
    out = outputs[str(DEFAULT)]
    # Act
    z = out["pac_z"][1, 1]
    # Assert
    assert np.allclose(z, 0.0, atol=1e-3)


# --- amp_aggregation="mean" -------------------------------------------------
def test_mean_changes_mi_values(outputs):
    # Arrange
    default = outputs[str(DEFAULT)]["mi"][:, 0]
    # Act
    mean = outputs[str(MEAN)]["mi"][:, 0]
    # Assert
    assert not np.allclose(mean, default)


def test_mean_is_identical_on_the_per_phase_einsum_path():
    """Chunks above ``dense_chunk_limit_gb`` use a per-phase einsum instead of
    one broadcast product; "mean" must aggregate identically on both."""
    # Arrange
    phase, amplitude = make_phase_amplitude()
    dense = ModulationIndex(amp_aggregation="mean")
    einsum = ModulationIndex(amp_aggregation="mean")
    einsum.dense_chunk_limit_gb = 0
    # Act
    got = einsum(phase, amplitude)["mi"]
    # Assert
    assert torch.allclose(got, dense(phase, amplitude)["mi"], atol=1e-6)


def test_mean_mi_is_differentiable():
    # Arrange
    phase, amplitude = make_phase_amplitude()
    amplitude = amplitude[:, :1].clone().requires_grad_(True)
    mi = ModulationIndex(amp_aggregation="mean")
    # Act
    mi(phase[:, :1], amplitude)["mi"].sum().backward()
    # Assert
    assert torch.isfinite(amplitude.grad).all() and amplitude.grad.abs().sum() > 0


# --- zero_channel="nan" -----------------------------------------------------
@pytest.mark.parametrize("opts", NAN_SETS, ids=str)
@pytest.mark.parametrize("key", PAC_KEYS)
def test_zero_channel_nan_sets_zero_pac_window_to_nan(outputs, opts, key):
    # Arrange
    out = outputs[str(opts)][key]
    # Act
    nan = np.isnan(out)
    # Assert
    assert nan[1, 1].all() and nan.sum() == nan[1, 1].size


@pytest.mark.parametrize("opts", NAN_SETS, ids=str)
@pytest.mark.parametrize("key", MI_KEYS)
def test_zero_channel_nan_sets_zero_amplitude_channel_to_nan(outputs, opts, key):
    # Arrange
    out = outputs[str(opts)][key]
    # Act
    nan = np.isnan(out)
    # Assert
    assert nan[:, 1].all() and nan.sum() == nan[:, 1].size


def test_zero_channel_nan_flags_constant_nonzero_window():
    # Arrange
    pac = PAC(**pac_kwargs(), zero_channel="nan")
    x = make_signal()
    x[0, 0] = 3.25
    # Act
    nan = np.isnan(pac(x)["pac"].numpy())
    # Assert
    assert nan[0, 0].all() and nan.sum() == 2 * nan[0, 0].size


def test_zero_channel_nan_keeps_microvolt_scale_signal():
    """Data in volts (~1e-6) is not 'flat': the flatness rule is scale-free."""
    # Arrange
    pac = PAC(**pac_kwargs(), zero_channel="nan")
    x = make_signal() * 1e-6
    # Act
    pac_values = pac(x)["pac"].numpy()
    # Assert
    assert np.isfinite(pac_values[0]).all()


# --- metadata and validation ------------------------------------------------
def _records(opts):
    pac = PAC(**pac_kwargs(), **opts)
    mi = ModulationIndex(**opts)
    phase, amplitude = make_phase_amplitude()
    return {
        "PAC result": pac(make_signal()),
        "PAC.options": pac.options,
        "ModulationIndex result": mi(phase, amplitude),
        "surrogate result": mi.compute_surrogates(phase, amplitude, n_perm=2),
        "ModulationIndex.options": mi.options,
    }


@pytest.mark.parametrize("opts", [EXPLICIT_DEFAULT, MEAN_NAN], ids=str)
def test_settings_are_recorded_in_every_result_dict(opts):
    # Arrange
    records = _records(opts)
    # Act
    recorded = {
        name: (r["amp_aggregation"], r["zero_channel"]) for name, r in records.items()
    }
    # Assert
    assert set(recorded.values()) == {(opts["amp_aggregation"], opts["zero_channel"])}


@pytest.mark.parametrize(
    "bad", [{"amp_aggregation": "median"}, {"zero_channel": "zero"}], ids=str
)
def test_unknown_option_value_raises_in_modulation_index(bad):
    # Arrange
    kwargs = dict(bad)
    # Act
    construct = lambda: ModulationIndex(**kwargs)
    # Assert
    with pytest.raises(ValueError):
        construct()


@pytest.mark.parametrize(
    "bad", [{"amp_aggregation": "median"}, {"zero_channel": "zero"}], ids=str
)
def test_unknown_option_value_raises_in_pac(bad):
    # Arrange
    kwargs = {**pac_kwargs(), **bad}
    # Act
    construct = lambda: PAC(**kwargs)
    # Assert
    with pytest.raises(ValueError):
        construct()


# EOF
