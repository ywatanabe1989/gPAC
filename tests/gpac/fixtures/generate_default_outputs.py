#!/usr/bin/env python3
"""Regenerate ``default_outputs.npz``: gPAC outputs with DEFAULT options.

The fixture was produced BEFORE ``amp_aggregation`` / ``zero_channel`` existed,
so ``test_mi_options.py`` can prove the default path is unchanged. Do not
regenerate it unless the default behaviour is meant to change.

    PYTHONPATH=src python tests/gpac/fixtures/generate_default_outputs.py
"""

from pathlib import Path

import numpy as np
import torch

FIXTURE = Path(__file__).with_name("default_outputs.npz")
FS = 256.0
SEQ_LEN = 1_024


def make_signal(seed: int = 0) -> torch.Tensor:
    """(batch=2, channels=2, time) coupled + noise signal, one all-zero channel."""
    rng = np.random.default_rng(seed)
    t = np.arange(SEQ_LEN) / FS
    x = np.empty((2, 2, SEQ_LEN))
    for b in range(2):
        for c in range(2):
            slow = np.sin(2 * np.pi * 6.0 * t)
            env = 1.0 + 0.8 * slow
            fast = 0.3 * env * np.sin(2 * np.pi * 80.0 * t)
            x[b, c] = slow + fast + 0.2 * rng.standard_normal(SEQ_LEN)
    x[1, 1] = 0.0
    return torch.tensor(x, dtype=torch.float32)


def make_phase_amplitude(seed: int = 1):
    """(batch=1, channels=2, freqs=3, segments=2, time=512) phase/amplitude."""
    g = torch.Generator().manual_seed(seed)
    phase = torch.rand(1, 2, 3, 2, 512, generator=g) * 2 * np.pi - np.pi
    amplitude = (
        1.0 + 0.5 * torch.cos(phase) + 0.1 * torch.rand(1, 2, 3, 2, 512, generator=g)
    )
    amplitude[:, 1] = 0.0
    return phase, amplitude


def pac_kwargs():
    return dict(
        seq_len=SEQ_LEN,
        fs=FS,
        pha_range_hz=(2.0, 20.0),
        amp_range_hz=(40.0, 110.0),
        pha_n_bands=4,
        amp_n_bands=4,
        n_perm=10,
        compile_mode=False,
        device_ids=[],
        random_seed=42,
    )


def compute_outputs(**options) -> dict:
    from gpac import PAC
    from gpac.core._ModulationIndex import ModulationIndex

    pac = PAC(**pac_kwargs(), **options)
    out = pac(make_signal(), compute_distributions=True)
    mi = ModulationIndex(n_bins=18, temperature=0.01, **options)
    phase, amplitude = make_phase_amplitude()
    mi_out = mi(phase, amplitude, compute_distributions=True)
    sur = mi.compute_surrogates(
        phase,
        amplitude,
        n_perm=5,
        pac_values=mi_out["mi"],
        return_surrogates=True,
        generator=torch.Generator().manual_seed(0),
    )
    return {
        "pac": out["pac"].numpy(),
        "pac_z": out["pac_z"].numpy(),
        "pac_amplitude_distributions": out["amplitude_distributions"].numpy(),
        "mi": mi_out["mi"].numpy(),
        "mi_amplitude_distributions": mi_out["amplitude_distributions"].numpy(),
        "mi_surrogates": sur["surrogates"].numpy(),
        "mi_pac_z": sur["pac_z"].numpy(),
    }


if __name__ == "__main__":
    outputs = compute_outputs()
    np.savez(FIXTURE, **outputs)
    for key, value in outputs.items():
        print(key, value.shape, float(np.nansum(value)))
