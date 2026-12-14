<!-- ---
!-- Timestamp: 2025-06-14 06:03:55
!-- Author: ywatanabe
!-- File: /ssh:ywatanabe@sp:/home/ywatanabe/proj/gPAC/README.md
!-- --- -->

# gPAC: GPU-Accelerated Phase-Amplitude Coupling

[![PyPI version](https://badge.fury.io/py/gpu-pac.svg)](https://badge.fury.io/py/gpu-pac)
[![pytest](https://github.com/ywatanabe1989/gPAC/actions/workflows/tests.yml/badge.svg)](https://github.com/ywatanabe1989/gPAC/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/ywatanabe1989/gPAC/branch/main/graph/badge.svg)](https://codecov.io/gh/ywatanabe1989/gPAC)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

`gPAC` is a PyTorch-based package for efficient computation of Phase-Amplitude Coupling (PAC) using Modulation Index (MI) with GPU acceleration. It provides:

- **341.8x speedup** over TensorPAC (developer-reported; the ratio depends on band count, surrogate count, precision, hardware, and whether transfer and warmup are counted)
- **Smart memory management** with auto/chunked/sequential strategies
- **Differentiable MI** (autograd through filter, Hilbert and MI; see [Differentiability](#differentiability) for what this does and does not mean)
- **Production-ready** with comprehensive tests and examples
- **High correlation with TensorPAC** (0.81 ± 0.04 across diverse PAC configurations)

## 🎯 Example Applications

<div align="center">
  <table>
    <tr>
      <td align="center">
        <img src="./examples/gpac/example__PAC_out/01_static_pac_analysis.gif" alt="Static PAC Analysis" width="350">
        <br><b>Static PAC Analysis</b>
        <br>Comodulogram visualization
      </td>
      <td align="center">
        <img src="./examples/gpac/example__PAC_out/02_trainable_pac_classification.gif" alt="Trainable PAC Classification" width="350">
        <br><b>Trainable PAC Classification</b>
        <br>Deep learning integration
      </td>
    </tr>
    <tr>
      <td align="center">
        <img src="./examples/gpac/example__PAC_out/03_pac_comparison.gif" alt="PAC Comparison" width="350">
        <br><b>Static vs Trainable Comparison</b>
        <br>Performance & accuracy analysis
      </td>
      <td align="center">
        <img src="./examples/gpac/example__PAC_out/04_pac_distributions_analysis.gif" alt="Amplitude Distributions" width="350">
        <br><b>Amplitude Distributions</b>
        <br>Phase preference for clinical analysis
      </td>
    </tr>
  </table>
</div>

## 🔬 PAC Values Comparison with TensorPAC

<div align="center">
  <table>
    <tr>
      <td align="center">
        <img src="./benchmark/pac_values_comparison_with_tensorpac/generate_16_comparison_pairs_out/comparison_pair_01.gif" alt="Comparison Pair 1" width="250">
        <br><b>Phase: 4Hz, Amp: 40Hz</b>
        <br>Correlation: 0.826
      </td>
      <td align="center">
        <img src="./benchmark/pac_values_comparison_with_tensorpac/generate_16_comparison_pairs_out/comparison_pair_04.gif" alt="Comparison Pair 4" width="250">
        <br><b>Phase: 12Hz, Amp: 100Hz</b>
        <br>Correlation: 0.730
      </td>
      <td align="center">
        <img src="./benchmark/pac_values_comparison_with_tensorpac/generate_16_comparison_pairs_out/correlation_summary_visualization.gif" alt="Correlation Summary" width="250">
        <br><b>Overall Correlation</b>
        <br>0.811 ± 0.042 (n=16)
      </td>
    </tr>
  </table>
  
  <i>Click images to view full size. Ground truth PAC locations marked with crosses.</i>
</div>


## 📊 Performance Benchmarks

<div align="center">
  <table>
    <tr>
      <td align="center">
        <img src="./benchmark/parameter_sweep/_parameter_sweep_helper_visualize_out/01_parameter_scaling_on_grids_y-not-shared.gif" alt="Parameter Scaling" width="350">
        <br><b>Parameter Scaling Comparison</b>
        <br>gPAC (blue) vs TensorPAC (red)
      </td>
      <td align="center">
        <img src="./benchmark/parameter_sweep/_parameter_sweep_helper_analyze_out/gpac_performance_analysis.gif" alt="Performance Analysis" width="350">
        <br><b>Performance Analysis</b>
        <br>Speed & memory efficiency
      </td>
    </tr>
  </table>
  
  <i>Click images to view detailed performance metrics</i>
</div>


## 🚀 Quick Start

```bash
# Installation
pip install gpu-pac
```

### Quick Start

```python
import torch
from torch.utils.data import DataLoader
from gpac import PAC
from gpac.dataset import SyntheticDataGenerator

# Generate synthetic PAC dataset
generator = SyntheticDataGenerator(fs=512, duration_sec=2.0)
dataset = generator.dataset(n_samples=100, balanced=True)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# Method 1: Specify frequency range and number of bands
pac_model = PAC(
    seq_len=dataset[0][0].shape[-1],
    fs=512,
    pha_range_hz=(2, 20),    # Phase: 2-20 Hz
    pha_n_bands=10,          # 10 linearly spaced bands
    amp_range_hz=(30, 100),  # Amplitude: 30-100 Hz  
    amp_n_bands=10,          # 10 linearly spaced bands
)

# Method 2: Direct band specification (alternative)
# pac_model = PAC(
#     seq_len=dataset[0][0].shape[-1],
#     fs=512,
#     pha_bands_hz=[[4, 8], [8, 12], [12, 20]],      # Theta, Alpha, Beta
#     amp_bands_hz=[[30, 50], [50, 80], [80, 120]],  # Low, Mid, High Gamma
# )

# Move to GPU if available
device = 'cuda' if torch.cuda.is_available() else 'cpu'
pac_model = pac_model.to(device)

# Process a batch
for signals, labels, metadata in dataloader:
    signals = signals.to(device)
    
    # Calculate PAC
    results = pac_model(signals)
    pac_values = results['pac']  # Shape: (batch, channels, pha_bands, amp_bands)
    
    print(f"Batch PAC shape: {pac_values.shape}")
    print(f"Max PAC value: {pac_values.max().item():.3f}")
    
    # Access frequency band definitions
    print(f"Phase bands: {pac_model.pha_bands_hz}")  # Tensor of shape (n_pha, 2) with [low, high] Hz
    print(f"Amplitude bands: {pac_model.amp_bands_hz}")  # Tensor of shape (n_amp, 2) with [low, high] Hz
    
    # Advanced: Get amplitude distributions for phase preference analysis
    results_with_dist = pac_model(signals, compute_distributions=True)
    amp_distributions = results_with_dist['amplitude_distributions']
    print(f"Amplitude distributions shape: {amp_distributions.shape}")
    # Shape: (batch, channels, pha_bands, amp_bands, n_phase_bins=18)
    
    break  # Just show first batch
```

For more examples, see the [examples directory](./examples/).

### 📊 Amplitude Distributions for Clinical Analysis

The `compute_distributions=True` option provides detailed phase preference analysis, particularly useful for seizure detection and neurophysiological research:

```python
# Compute PAC with amplitude distributions
results = pac_model(signals, compute_distributions=True)

# Access distributions
pac_values = results['pac']
amp_distributions = results['amplitude_distributions']
phase_bin_centers = results['phase_bin_centers']  # Phase bins in radians

# Analyze phase preference for strongest coupling
batch_idx, ch_idx = 0, 0
max_idx = pac_values[batch_idx, ch_idx].argmax()
pha_idx, amp_idx = np.unravel_index(max_idx, pac_values[batch_idx, ch_idx].shape)

# Get the amplitude distribution across phase bins
phase_dist = amp_distributions[batch_idx, ch_idx, pha_idx, amp_idx]

# Calculate phase preference metrics
preferred_phase = phase_bin_centers[phase_dist.argmax()]
distribution_entropy = -torch.sum(phase_dist * torch.log(phase_dist + 1e-10))

print(f"Preferred phase: {preferred_phase * 180/np.pi:.1f}°")
print(f"Distribution entropy: {distribution_entropy:.3f}")
```

**Clinical Applications:**
- **Seizure onset detection**: Phase preference changes may precede visible PAC strength changes
- **Distribution shape analysis**: Bimodal distributions indicate competing neural dynamics
- **Temporal tracking**: Monitor distribution evolution for state transitions
- **Network synchronization**: Compare distributions across frequency pairs

## 🔧 Core Features

### Flexible Frequency Band Configuration
- **Range-based**: Specify frequency range and number of bands for automatic spacing
- **Direct specification**: Define custom frequency bands for precise control
- **Standard bands**: Compatible with theta, alpha, beta, gamma conventions
- **High resolution**: Support for 50+ bands for detailed analysis
- **Band access**: Direct access to frequency band definitions via `pac.pha_bands_hz` and `pac.amp_bands_hz` properties

### GPU Optimization
- **Multi-GPU support**: Automatic data parallelism across GPUs
- **FP16 mode**: Half-precision computation for 2x memory efficiency
- **Torch compilation**: JIT compilation for additional speedup
- **Batch processing**: Efficient handling of multiple signals

### Scientific Features
- **Permutation testing**: Statistical validation with n_perm surrogates
- **Z-score normalization**: Automatic statistical significance testing
- **Modulation Index**: Tort-style MI, (log N - H)/log N with 18 phase bins, using soft phase binning and per-bin amplitude sums by default, or Tort's per-bin means with `amp_aggregation="mean"` (see below)
- **Differentiability**: autograd gradients for the amplitude and the phase path (see below)
- **Amplitude distributions**: Optional phase preference analysis for clinical applications

### Differentiability

What is verified (`tests/gpac/test_differentiability.py`):

- Phases are assigned to the 18 bins by a softmax over `-|phase - centre| / 0.01`, not by a hard
  histogram. Gradients therefore reach both the amplitude and the phase, and float64
  `torch.autograd.gradcheck` passes for both paths of `ModulationIndex`.
- The phase-path gradient is close to zero for most samples. With a temperature of 0.01 rad,
  samples more than 0.05 rad from a bin edge get about 1e-5 of the gradient of samples within
  0.01 rad of an edge. In practice the gradient is carried by the amplitude path and by the few
  samples near bin edges.
- `|.|` and `fmod` make the MI non-differentiable at bin centres and at +-pi (a set of measure zero).
- `PAC` itself computes in float32 (the Hilbert transform casts to float32). float64 input to
  `PAC` raises, so end-to-end float64 gradcheck is not possible. `ModulationIndex` keeps float64
  when given float64 inputs.
- The surrogate z-score is also differentiable with respect to the input, but the circular-shift
  cut points are random integers and are not differentiated.

### Differences from Tort et al. (2010)

`tests/gpac/test_tort_mi_oracle.py` compares gPAC with an independent float64 Tort MI.

- By default (`amp_aggregation="sum"`) gPAC sums the amplitude in each phase bin. Tort's MI
  averages it. If the phase occupancy is not uniform, gPAC's MI is above 0 even for a constant
  amplitude. In the test case it is 0.149, where Tort gives 0. For band-limited signals the offset
  is small but systematic: about +7e-4 on 20-s windows. `amp_aggregation="mean"` removes it
  (see "MI options" below).
- Soft binning differs from hard binning by less than 6e-4 in the same tests.
- The z-score is `(MI - mean_s) / (sqrt(var_s + 1e-10) + 1e-10)`, which floors the surrogate SD at
  1e-5. On long windows with weak coupling, where surrogate SDs are about 1e-5, |z| shrinks.

### MI options (opt-in)

Two options change how the MI is computed. Both default to the historical behaviour, so existing
results stay reproducible bit for bit; set them explicitly when you want the other behaviour.

```python
pac = PAC(seq_len, fs, amp_aggregation="mean", zero_channel="nan")
out = pac(x)
out["amp_aggregation"], out["zero_channel"]   # ("mean", "nan"); also in pac.options
```

`amp_aggregation`: `"sum"` (default) or `"mean"`

- `"sum"` sums the amplitude per phase bin, then normalises to a distribution.
- `"mean"` averages the amplitude per phase bin (Tort et al., 2010), then normalises and computes
  KL / log N. Phase occupancy no longer inflates the MI: the constant-amplitude case above gives
  0 instead of 0.149, and against the independent Tort oracle the mean absolute MI error falls
  from 7.1e-4 to 2.3e-5 (`tests/gpac/test_tort_mi_oracle_mean.py`). Peak cells and preferred
  phases agree with Tort for both settings.
- Use `"mean"` for new analyses, for comparisons with other Tort-MI implementations, and whenever
  phase occupancy is uneven (non-sinusoidal or short rhythms, short windows). Keep `"sum"` only to
  reproduce results computed with gPAC <= 0.3.x.
- Caveat: with soft binning, a bin next to an occupied one borrows the samples near their shared
  edge. When whole bins are empty (phases confined to part of the circle), `"mean"` gives a lower
  MI than Tort (0.226 vs 0.262 in the test with 9 of 18 bins empty).

`zero_channel`: `"as_is"` (default) or `"nan"`

- `"as_is"` processes an all-zero channel like any other. Its MI is 1.0 (maximal) and its z is 0,
  so a dropout filled with zeros looks like strong coupling.
- `"nan"` returns NaN for `pac`, `pac_z` and the amplitude distributions of every
  channel/segment whose input window is all zero or flat (standard deviation at most 1e-6 times
  its mean absolute value, which is independent of the signal's units), and wherever an amplitude
  envelope is identically zero (`ModulationIndex`, including its surrogates).
- Use `"nan"` whenever missing data may be zero-filled, then drop or impute NaN results
  downstream. Note that NaN propagates through means: use `nanmean` when averaging.

Store both settings with your results; every result dict carries them.

## 🤝 Contributing

Contributions are welcome! Please see our [contributing guidelines](CONTRIBUTING.md).

## 📖 Citation

If you use gPAC in your research, please cite:

```bibtex
@software{watanabe2025gpac,
  author = {Watanabe, Yusuke},
  title = {gPAC: GPU-Accelerated Phase-Amplitude Coupling},
  year = {2025},
  url = {https://github.com/ywatanabe1989/gPAC}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- TensorPAC team for the reference implementation
- For fair comparison with TensorPAC, use identical frequency bands as demonstrated in `./benchmark/pac_values_comparison_with_tensorpac/generate_16_comparison_pairs.py`

<!-- EOF -->