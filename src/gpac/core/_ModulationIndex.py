#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Timestamp: "2025-06-09 15:25:08 (ywatanabe)"
# File: /ssh:ywatanabe@sp:/home/ywatanabe/proj/gPAC/src/gpac/core/_ModulationIndex.py
# ----------------------------------------
import os

__FILE__ = "./src/gpac/core/_ModulationIndex.py"
__DIR__ = os.path.dirname(__FILE__)
# ----------------------------------------

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._mi_options import (
    bin_means,
    bin_occupancy,
    fill_nan,
    validate_mi_options,
    validate_shapes,
    zero_amplitude_mask,
)


class ModulationIndex(nn.Module):
    """
    Optimized modulation index computation with reduced loops.
    The modulation index quantifies the non-uniformity of amplitude
    distribution across phase bins using Shannon entropy.
    Formula: MI = 1 + sum(p * log(p))/log(N) where sum(p * log(p)) = -H
    This exactly matches TensorPAC's implementation (Tort et al. 2010).
    Uses differentiable soft binning with softmax for gradient-based optimization.
    """

    # Chunks below this size (GB) use one broadcast product; larger ones fall
    # back to a per-phase-band einsum. Both give the same per-bin sums.
    dense_chunk_limit_gb = 30

    def __init__(
        self,
        n_bins: int = 18,
        temperature: float = 0.01,
        fp16: bool = False,
        amp_aggregation: str = "sum",
        zero_channel: str = "as_is",
    ) -> None:
        """
        Initialize ModulationIndex calculator with soft binning for differentiability.
        Parameters
        ----------
        n_bins : int
            Number of phase bins (default: 18, i.e., 20 degrees per bin)
        temperature : float
            Temperature parameter for soft binning (default: 0.01)
            Lower values approach hard binning while maintaining differentiability
        amp_aggregation : {"sum", "mean"}
            "sum" (default, historical): amplitude summed per phase bin.
            "mean": amplitude averaged per bin (Tort et al., 2010), so uneven
            phase occupancy does not inflate MI. See ``gpac.core._mi_options``.
        zero_channel : {"as_is", "nan"}
            "as_is" (default): an all-zero amplitude gives MI = 1.0.
            "nan": MI, distributions and surrogates are NaN where the
            amplitude envelope is identically zero (MI undefined).
        """
        super().__init__()
        if n_bins <= 0:
            raise ValueError(f"n_bins must be positive, got {n_bins}")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        validate_mi_options(amp_aggregation, zero_channel)
        self.amp_aggregation = amp_aggregation
        self.zero_channel = zero_channel

        self.n_bins = n_bins
        self.epsilon = 1e-5 if fp16 else 1e-10
        self.temperature = temperature
        self.fp16 = fp16
        self._chunk_cache = {}

        phase_bins = torch.linspace(-np.pi, np.pi, n_bins + 1)
        phase_bin_centers = (phase_bins[1:] + phase_bins[:-1]) / 2
        uniform_entropy = torch.tensor(np.log(n_bins))

        if fp16:
            phase_bins = phase_bins.half()
            phase_bin_centers = phase_bin_centers.half()
            uniform_entropy = uniform_entropy.half()

        self.register_buffer("phase_bins", phase_bins)
        self.register_buffer("phase_bin_centers", phase_bin_centers)
        self.register_buffer("uniform_entropy", uniform_entropy)

    def _get_chunk_size(
        self, batch_channels, freqs_phase, segments, time, freqs_amplitude
    ):
        cache_key = (batch_channels, freqs_phase, segments, time)

        if cache_key in self._chunk_cache:
            return self._chunk_cache[cache_key]

        available_memory_gb = 75
        bytes_per_element = 2 if self.fp16 else 4
        estimated_memory_per_freq = (
            batch_channels
            * freqs_phase
            * segments
            * time
            * self.n_bins
            * bytes_per_element
        ) / 1e9
        max_freqs_per_chunk = min(
            freqs_amplitude,
            max(1, int(available_memory_gb / estimated_memory_per_freq)),
        )
        chunk_size = max(min(max_freqs_per_chunk, freqs_amplitude), 16)

        self._chunk_cache[cache_key] = chunk_size
        return chunk_size

    def forward(
        self,
        phase: torch.Tensor,
        amplitude: torch.Tensor,
        compute_distributions: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Calculate modulation index from phase and amplitude signals.

        Parameters
        ----------
        phase : torch.Tensor
            Phase values in radians with shape:
            (batch, channels, freqs_phase, segments, time)
        amplitude : torch.Tensor
            Amplitude values with shape:
            (batch, channels, freqs_amplitude, segments, time)
        compute_distributions : bool
            If True, compute and return amplitude distributions (slower).

        Returns
        -------
        dict
            Dictionary containing:
            - 'mi': MI values per segment, shape (batch, channels, segments, freqs_phase, freqs_amplitude)
            - 'amplitude_distributions': Amplitude distributions (None if compute_distributions=False)
            - 'phase_bin_centers': Center values of phase bins in radians
            - 'phase_bin_edges': Edge values of phase bins in radians
        """
        batch, channels, freqs_phase, segments, time = phase.shape
        batch_amp, channels_amp, freqs_amplitude, segments_amp, time_amp = (
            amplitude.shape
        )

        self._validate_shapes(phase.shape, amplitude.shape)

        # Phase binning depends ONLY on phase. It is computed here and (for
        # surrogates) can be reused across permutations -- see
        # `_compute_weights` / `_mi_from_weights`.
        weights_vectorized = self._compute_weights(phase)

        mi_per_segment_tensor, amp_dists_tensor = self._mi_from_weights(
            weights_vectorized,
            amplitude,
            compute_distributions,
        )

        return {
            "mi": mi_per_segment_tensor,
            "amplitude_distributions": amp_dists_tensor,
            "phase_bin_centers": self.phase_bin_centers.to(
                mi_per_segment_tensor.device
            ),
            "phase_bin_edges": self.phase_bins.to(mi_per_segment_tensor.device),
            **self.options,
        }

    @property
    def options(self) -> Dict[str, str]:
        """The opt-in MI settings, to store alongside results."""
        return {
            "amp_aggregation": self.amp_aggregation,
            "zero_channel": self.zero_channel,
        }

    def _validate_shapes(self, phase_shape, amplitude_shape):
        """Validate shape compatibility between phase and amplitude."""
        validate_shapes(phase_shape, amplitude_shape)

    def _phase_binning(self, phase: torch.Tensor) -> torch.Tensor:
        """Assign phases to bins using differentiable soft binning."""
        n_phases = phase.shape[0]
        effective_temperature = self.temperature

        if n_phases > 10_000_000:
            effective_temperature = 0.01

        phase_expanded = phase.unsqueeze(-1)
        centers_expanded = self.phase_bin_centers.to(phase.device).unsqueeze(0)

        diff = phase_expanded - centers_expanded
        diff = torch.fmod(diff + np.pi, 2 * np.pi) - np.pi

        similarity = -torch.abs(diff) / effective_temperature
        weights = F.softmax(similarity, dim=-1)

        return weights

    def _compute_weights(self, phase: torch.Tensor) -> torch.Tensor:
        """Phase-bin weights (softmax) for a phase tensor, computed once.

        Weights depend ONLY on phase, so they are invariant across surrogate
        permutations (which swap amplitude blocks, never the phase).
        `compute_surrogates` reuses these across all permutations instead of
        rerunning the softmax per permutation.

        phase: (batch, channels, freqs_phase, segments, time)
        returns: (batch*channels, freqs_phase, segments, time, n_bins)
        """
        batch, channels, freqs_phase, segments, time = phase.shape
        weights = self._phase_binning(phase.reshape(-1))
        return weights.view(batch * channels, freqs_phase, segments, time, self.n_bins)

    def _mi_from_weights(
        self,
        weights_vectorized: torch.Tensor,
        amplitude: torch.Tensor,
        compute_distributions: bool = False,
    ) -> tuple:
        """MI from precomputed weights + amplitude (the post-binning half of
        `forward`). Shared by `forward` and `compute_surrogates`.

        weights_vectorized: (batch*channels, freqs_phase, segments, time, n_bins)
        amplitude: (batch, channels, freqs_amplitude, segments, time)
        returns reshaped (mi_per_segment_tensor, amp_dists_tensor).
        """
        batch, channels, freqs_amplitude, segments, time = amplitude.shape
        freqs_phase = weights_vectorized.shape[1]

        amp_vectorized = amplitude.reshape(
            batch * channels, freqs_amplitude, segments, time
        )
        mi_vec, amp_dist_vec = self._compute_mi_vectorized(
            weights_vectorized, amp_vectorized, compute_distributions
        )
        mi_tensor = mi_vec.view(batch, channels, segments, freqs_phase, freqs_amplitude)
        amp_dists_tensor = None
        if compute_distributions and amp_dist_vec is not None:
            amp_dists_tensor = amp_dist_vec.view(
                batch,
                channels,
                segments,
                freqs_phase,
                freqs_amplitude,
                self.n_bins,
            )
        if self.zero_channel == "nan":
            zero = zero_amplitude_mask(amplitude)
            mi_tensor = fill_nan(mi_tensor, zero)
            amp_dists_tensor = fill_nan(amp_dists_tensor, zero)
        return mi_tensor, amp_dists_tensor

    def _compute_mi_vectorized(
        self,
        weights: torch.Tensor,
        amplitude: torch.Tensor,
        compute_distributions: bool = False,
    ) -> tuple:
        """
        Memory-efficient MI computation following TensorPAC's approach.

        Parameters
        ----------
        weights : torch.Tensor
            Phase bin weights, shape (batch*channels, freqs_phase, segments, time, n_bins)
        amplitude : torch.Tensor
            Amplitude values, shape (batch*channels, freqs_amplitude, segments, time)

        Returns
        -------
        tuple
            (mi_per_segment, amplitude_distributions)
        """
        batch_channels, freqs_phase, segments, time, n_bins = weights.shape
        _, freqs_amplitude, _, _ = amplitude.shape

        # Output follows the input precision (float32 inputs -> float32, as
        # before). Hard-coding float32 here silently truncated float64 inputs
        # and made float64 gradcheck impossible.
        if self.fp16:
            dtype = torch.float16
        else:
            dtype = torch.promote_types(
                torch.promote_types(weights.dtype, amplitude.dtype), torch.float32
            )

        mi_per_segment = torch.zeros(
            (batch_channels, segments, freqs_phase, freqs_amplitude),
            device=weights.device,
            dtype=dtype,
        )

        if compute_distributions:
            amp_distributions = torch.zeros(
                (batch_channels, segments, freqs_phase, freqs_amplitude, n_bins),
                device=weights.device,
                dtype=dtype,
            )
        else:
            amp_distributions = None

        chunk_size = self._get_chunk_size(
            batch_channels, freqs_phase, segments, time, freqs_amplitude
        )
        bytes_per_element = 2 if self.fp16 else 4
        if self.amp_aggregation == "mean":
            occupancy = bin_occupancy(weights)

        for amp_start in range(0, freqs_amplitude, chunk_size):
            amp_end = min(amp_start + chunk_size, freqs_amplitude)
            amp_chunk = amplitude[:, amp_start:amp_end]

            amp_dist_per_seg = torch.zeros(
                (batch_channels, freqs_phase, amp_chunk.shape[1], segments, n_bins),
                device=weights.device,
                dtype=dtype,
            )

            chunk_memory_gb = (
                batch_channels
                * freqs_phase
                * amp_chunk.shape[1]
                * segments
                * n_bins
                * bytes_per_element
            ) / 1e9

            if chunk_memory_gb < self.dense_chunk_limit_gb:
                weights_exp = weights.unsqueeze(2)
                amp_exp = amp_chunk.unsqueeze(1).unsqueeze(-1)
                weighted_distributions = weights_exp * amp_exp
                amp_dist_per_seg = weighted_distributions.sum(dim=4)
            else:
                for p_idx in range(freqs_phase):
                    pha_weights = weights[:, p_idx]
                    amp_dist_per_seg[:, p_idx] = torch.einsum(
                        "bast,bstn->basn", amp_chunk, pha_weights
                    )

            if self.amp_aggregation == "mean":
                amp_dist_per_seg = bin_means(amp_dist_per_seg, occupancy)

            amp_sum_per_seg = amp_dist_per_seg.sum(dim=-1, keepdim=True)
            amp_dist_per_seg_norm = amp_dist_per_seg / (amp_sum_per_seg + self.epsilon)
            amp_dist_per_seg_norm = torch.clamp(amp_dist_per_seg_norm, min=self.epsilon)

            log_p_per_seg = torch.log(amp_dist_per_seg_norm)
            neg_entropy_per_seg = (amp_dist_per_seg_norm * log_p_per_seg).sum(dim=-1)
            mi_per_seg_vals = 1 + neg_entropy_per_seg / self.uniform_entropy

            mi_per_segment[:, :, :, amp_start:amp_end] = mi_per_seg_vals.permute(
                0, 3, 1, 2
            )

            if compute_distributions:
                # Correct assignment: [batch_channels, segments, freqs_phase, freqs_amplitude, n_bins]
                amp_distributions[:, :, :, amp_start:amp_end, :] = (
                    amp_dist_per_seg_norm.permute(0, 3, 1, 2, 4)
                )

        return (mi_per_segment, amp_distributions)

    def compute_surrogates(
        self,
        phase: torch.Tensor,
        amplitude: torch.Tensor,
        n_perm: int,
        chunk_size: int = 20,
        pac_values: torch.Tensor = None,
        return_surrogates: bool = False,
        generator: torch.Generator = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute surrogate statistics for significance testing using block-swapping.

        This method swaps time blocks of the amplitude signal to break the
        phase-amplitude coupling while preserving the temporal structure.

        Parameters
        ----------
        phase : torch.Tensor
            Phase values, shape (batch, channels, freqs_phase, segments, time)
        amplitude : torch.Tensor
            Amplitude values, shape (batch, channels, freqs_amplitude, segments, time)
        n_perm : int
            Number of permutations
        chunk_size : int
            Process permutations in chunks for memory efficiency
        pac_values : torch.Tensor, optional
            Original PAC values for z-score computation
        return_surrogates : bool
            If True, return all surrogate values (memory intensive)
        generator : torch.Generator, optional
            Random number generator for reproducible permutations
        Returns
        -------
        dict
            Dictionary containing:
            - 'surrogate_mean': Mean of surrogates
            - 'surrogate_std': Standard deviation of surrogates
            - 'pac_z': Z-scores (if pac_values provided)
            - 'surrogates': All surrogate MI values (if return_surrogates=True)
        """
        batch, channels, freqs_phase, segments, time = phase.shape
        _, _, freqs_amplitude, _, _ = amplitude.shape

        surrogate_sum = torch.zeros(
            batch,
            channels,
            segments,
            freqs_phase,
            freqs_amplitude,
            device=phase.device,
            dtype=phase.dtype,
        )
        surrogate_sum_sq = torch.zeros_like(surrogate_sum)

        if return_surrogates:
            surrogates = torch.zeros(
                batch,
                channels,
                segments,
                freqs_phase,
                freqs_amplitude,
                n_perm,
                device=phase.device,
                dtype=phase.dtype,
            )
        else:
            surrogates = None

        # OPTIMIZATION: phase-bin weights depend ONLY on phase, which is
        # identical across all permutations (surrogates swap amplitude blocks,
        # never phase). Compute the softmax weights ONCE here and reuse them in
        # every permutation via `_mi_from_weights`, instead of rerunning the
        # full forward() (which re-did the ~O(B*C*Fp*T*n_bins) softmax) per
        # permutation. This is VRAM-neutral and numerically identical: the
        # cut-point RNG below is unchanged, so pac_z is bit-for-bit equal.
        weights_vectorized = self._compute_weights(phase)

        for start_idx in range(0, n_perm, chunk_size):
            end_idx = min(start_idx + chunk_size, n_perm)
            current_chunk = end_idx - start_idx

            # Generate random cut points for block swapping
            # Cut point should be between 1 and time-1 to ensure both blocks have data
            if generator is not None:
                cut_points = torch.randint(
                    1, time, (current_chunk,), device=phase.device, generator=generator
                )
            else:
                cut_points = torch.randint(
                    1, time, (current_chunk,), device=phase.device
                )

            for perm_idx, cut_point in enumerate(cut_points):
                # Swap amplitude time blocks: [0:cut_point] and [cut_point:time]
                amplitude_swapped = torch.cat(
                    [
                        amplitude[..., cut_point:],  # Second block first
                        amplitude[..., :cut_point],  # First block second
                    ],
                    dim=-1,
                )

                # Compute MI reusing the precomputed phase weights; only the
                # swapped amplitude changes per permutation.
                surrogate_mi, _ = self._mi_from_weights(
                    weights_vectorized,
                    amplitude_swapped,
                    compute_distributions=False,
                )

                surrogate_sum += surrogate_mi
                surrogate_sum_sq += surrogate_mi**2

                if return_surrogates:
                    surrogates[..., start_idx + perm_idx] = surrogate_mi

        surrogate_mean = surrogate_sum / n_perm
        surrogate_var = (surrogate_sum_sq / n_perm) - (surrogate_mean**2)
        surrogate_std = torch.sqrt(surrogate_var + 1e-10)

        pac_z = None
        if pac_values is not None:
            pac_z = (pac_values - surrogate_mean) / (surrogate_std + 1e-10)

        return {
            "surrogate_mean": surrogate_mean,
            "surrogate_std": surrogate_std,
            "pac_z": pac_z,
            "surrogates": surrogates,
            **self.options,
        }


# EOF
