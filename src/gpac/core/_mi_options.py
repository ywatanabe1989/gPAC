#!/usr/bin/env python3
"""Opt-in modulation-index options shared by ``ModulationIndex`` and ``PAC``.

``amp_aggregation``
    ``"sum"`` (default): the amplitude in each phase bin is SUMMED before the
    per-bin values are normalised to a distribution. This is gPAC's historical
    behaviour; with uneven phase occupancy it inflates MI (a constant amplitude
    gives MI > 0 when some bins hold more samples than others).
    ``"mean"``: the amplitude in each bin is AVERAGED (Tort et al., 2010), so
    phase occupancy cancels out. Bins whose (soft) occupancy is below
    ``MIN_BIN_OCCUPANCY`` samples count as empty and get mean 0, as in Tort.

``zero_channel``
    ``"as_is"`` (default): an all-zero channel is processed like any other and
    yields MI = 1.0 and z = 0, which looks like maximal coupling.
    ``"nan"``: MI, z, surrogates and amplitude distributions are NaN where the
    MI is undefined: an amplitude envelope that is identically zero
    (``ModulationIndex``) or an input window that is all zero or flat, i.e. its
    standard deviation is at most ``FLAT_RTOL`` times its mean absolute value
    (``PAC``).
"""

import torch

AMP_AGGREGATIONS = ("sum", "mean")
ZERO_CHANNEL_MODES = ("as_is", "nan")
MIN_BIN_OCCUPANCY = 0.5
FLAT_RTOL = 1e-6


def validate_mi_options(amp_aggregation: str, zero_channel: str) -> None:
    """Raise ValueError for an unknown option value."""
    if amp_aggregation not in AMP_AGGREGATIONS:
        raise ValueError(
            f"amp_aggregation must be one of {AMP_AGGREGATIONS}, "
            f"got {amp_aggregation!r}"
        )
    if zero_channel not in ZERO_CHANNEL_MODES:
        raise ValueError(
            f"zero_channel must be one of {ZERO_CHANNEL_MODES}, got {zero_channel!r}"
        )


def validate_shapes(phase_shape, amplitude_shape) -> None:
    """Phase (B, C, Fp, S, T) and amplitude (B, C, Fa, S, T) must agree."""
    batch, channels, _, segments, time = phase_shape
    batch_amp, channels_amp, _, segments_amp, time_amp = amplitude_shape
    for name, a, b in (
        ("Batch size", batch, batch_amp),
        ("Channel size", channels, channels_amp),
        ("Time dimension", time, time_amp),
        ("Segment dimension", segments, segments_amp),
    ):
        if a != b:
            raise ValueError(f"{name} mismatch: phase={a}, amplitude={b}")


def bin_occupancy(weights: torch.Tensor) -> torch.Tensor:
    """Soft sample count per phase bin, in float32 or wider.

    weights: (BC, Fp, S, T, n_bins) -> (BC, Fp, 1, S, n_bins), broadcastable
    against the per-bin amplitude sums (BC, Fp, Fa, S, n_bins).
    """
    acc = torch.promote_types(weights.dtype, torch.float32)
    return weights.sum(dim=3, dtype=acc).unsqueeze(2)


def bin_means(amp_sums: torch.Tensor, occupancy: torch.Tensor) -> torch.Tensor:
    """Mean amplitude per bin; bins below MIN_BIN_OCCUPANCY are empty (0)."""
    occupied = occupancy >= MIN_BIN_OCCUPANCY
    means = amp_sums.to(occupancy.dtype) / occupancy.clamp_min(MIN_BIN_OCCUPANCY)
    means = torch.where(occupied, means, torch.zeros_like(means))
    return means.to(amp_sums.dtype)


def zero_amplitude_mask(amplitude: torch.Tensor) -> torch.Tensor:
    """(B, C, Fa, S, T) -> (B, C, S, 1, Fa): True where amplitude is all zero."""
    zero = (amplitude == 0).all(dim=-1)
    return zero.permute(0, 1, 3, 2).unsqueeze(3)


def flat_window_mask(x: torch.Tensor) -> torch.Tensor:
    """(B, C, S, T) -> (B, C, S, 1, 1): True for all-zero or flat windows."""
    xd = x.double() if x.device.type != "mps" else x.float()
    std = xd.std(dim=-1, unbiased=False)
    scale = xd.abs().mean(dim=-1)
    return (std <= FLAT_RTOL * scale).unsqueeze(-1).unsqueeze(-1)


def fill_nan(value, mask: torch.Tensor):
    """NaN where ``mask`` (broadcast over trailing dims) is True; None passes."""
    if value is None:
        return None
    while mask.dim() < value.dim():
        mask = mask.unsqueeze(-1)
    nan = torch.full((), float("nan"), dtype=value.dtype, device=value.device)
    return torch.where(mask.to(value.device), nan, value)


# EOF
