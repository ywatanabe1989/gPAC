# Changelog

All notable changes to gpu-pac will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] - 2027-01-01

First version on PyPI after 0.3.4. It contains everything below plus the random-seed work of 0.4.0,
which was tagged on GitHub but never uploaded to PyPI.

### Added
- `amp_aggregation` option for `PAC` and `ModulationIndex`: `"sum"` (default, unchanged) or
  `"mean"` (Tort et al., 2010: mean amplitude per phase bin). `"mean"` removes the occupancy bias
  of `"sum"` (constant amplitude with uneven phase occupancy: MI 0.149 -> 0) and brings the MI
  within 2.3e-5 (mean absolute error) of an independent Tort implementation, against 7.1e-4 for
  `"sum"`. Applies to soft binning, both chunking paths and the surrogates.
- `zero_channel` option for `PAC` and `ModulationIndex`: `"as_is"` (default, unchanged) or
  `"nan"`, which returns NaN for MI, z, surrogates and amplitude distributions of all-zero or flat
  channels/windows instead of MI = 1.0 and z = 0.
- Both settings are returned in every result dict, in `ModulationIndex.compute_surrogates`, in
  `PAC.get_memory_info()`, and as `PAC.options` / `ModulationIndex.options`.
- `deterministic` option for `PAC` and the function `gpac.set_deterministic`, which set PyTorch's
  deterministic mode and seed its global random generator.
- `phase_bin_edges` in the `PAC` result when `compute_distributions=True`.

### Changed
- Coming from 0.3.4: surrogates are seeded by default (`random_seed=42`), so z-scores repeat from
  run to run. `random_seed=None` restores unseeded surrogates.
- Surrogates reuse the phase-bin weights across permutations instead of recomputing them.

### Fixed
- `psutil` is now a dependency. `import gpac` needs it, but only the `testing` extra installed it, so
  the import failed after a plain `pip install gpu-pac`.
- `ModulationIndex` keeps float64 when given float64 input; it was silently reduced to float32.
- With `fp16=True` on a CPU, filtering runs in float32; half precision there could stall for minutes.

### Unchanged
- Default outputs are bit-identical to the previous main branch (cab38d4); the fixture is
  `tests/gpac/fixtures/default_outputs.npz`.

## [0.4.0] - 2025-09-01

GitHub tag only, never on PyPI. Its package metadata still said 0.3.4.

### Added
- **Random Seed Functionality**: Reproducible permutation testing for scientific reproducibility
  - Added `random_seed` parameter to PAC class (default: 42, following ML conventions)
  - PyTorch generator-based seeding for deterministic surrogate generation
  - Automatic GPU/CPU device handling for generators
  - Backward compatibility mode with `random_seed=None` for legacy behavior

### Features
- **Reproducible Results**: Same seed produces identical z-scores across runs and systems
- **Scientific Integrity**: Maintains excellent compatibility with existing analyses
  - Z-score correlation: **0.9908** (>99% consistency with unseeded version)
  - Mean absolute difference: **0.0911** (negligible impact on statistical power)
  - Raw PAC values remain perfectly identical (correlation = 1.0000)
- **User Experience**: Intuitive API design with sensible defaults
  - Default seed of 42 follows scikit-learn and ML conventions
  - Graceful degradation with `random_seed=None` preserves legacy workflows
  - No breaking changes to existing PAC API

### Technical Implementation
- **Thread-Safe**: PyTorch generator-based implementation ensures thread safety
- **Device-Aware**: Automatic generator device placement for CUDA compatibility  
- **Validation**: Comprehensive parameter validation with clear error messages
- **Performance**: Minimal computational overhead (~0.1% impact)

### Testing
- **Comprehensive Test Suite**: 6 new test functions covering all aspects
  - `test_random_seed_reproducibility()` - Identical results with same seed
  - `test_random_seed_different_results()` - Different surrogates with different seeds
  - `test_random_seed_default_value()` - Default seed verification
  - `test_random_seed_none_non_deterministic()` - Legacy behavior preservation  
  - `test_random_seed_parameter_validation()` - Input validation
  - `test_backward_compatibility_z_scores()` - Production validation with realistic signals
- **Production Validation**: Tested with n_perm=200, 2-second signals, multiple coupling strengths
- **Backward Compatibility**: Verified across different noise levels and signal characteristics

### Usage Examples
```python
# New default behavior (reproducible)
pac = PAC(..., random_seed=42, n_perm=200)
result1 = pac(signal)  # Deterministic z-scores

# Custom seed for different random sequences  
pac = PAC(..., random_seed=999, n_perm=200)
result2 = pac(signal)  # Different but reproducible z-scores

# Legacy mode (non-deterministic, backward compatible)
pac = PAC(..., random_seed=None, n_perm=200) 
result3 = pac(signal)  # Non-deterministic z-scores (original behavior)
```

### Scientific Impact
This implementation enables reproducible PAC research while maintaining full backward compatibility. Users with existing computational results (2+ months of computation) can continue using their analyses with complete confidence, while gaining reproducibility for future work.

## [0.3.0] - 2025-06-12

### Changed
- **BREAKING**: Changed default frequency band spacing from `log` to `linear`
- **BREAKING**: Changed default phase frequency range from `(4, 30)` Hz to `(2, 20)` Hz
- **BREAKING**: Changed default amplitude frequency range from `(60, 150)` Hz to `(60, 160)` Hz

### Improved
- Default parameters now better align with PAC literature recommendations
- Linear spacing provides more standard neuroscience frequency band distribution
- Phase range now covers key neural rhythms (delta through beta)
- Reduced issues with excessively wide bandwidths at higher frequencies

## [0.2.1] - 2025-06-12

### Fixed
- Changed default `fp16` parameter from `True` to `False` in PAC module
- Added automatic float32 conversion for fp16 outputs to ensure dtype consistency
- Fixed RuntimeError when using default parameters with mixed precision tensors

### Added
- Comprehensive fp16/float32 compatibility tests (25 new tests)
- Tests verify high correlation (>0.99) between fp16 and float32 results

## [0.2.0] - 2025-06-11

### Fixed
- Fixed biased surrogate generation (now uses full time range)
- Enhanced frequency band access as tensor properties

### Added
- Production-ready codebase after cleanup
- Maintained 99.6% test coverage

## [0.1.0] - 2025-06-10

### Added
- Initial release of gpu-pac (GPU-accelerated Phase-Amplitude Coupling)
- Ultra-fast PAC computation with 341.8x speedup over TensorPAC
- Smart memory management with auto/chunked/sequential strategies
- Full PyTorch integration with gradient support
- Multi-GPU support with DataParallel
- Trainable bandpass filters with pooling
- Comprehensive test suite
- TensorPAC compatibility layer
- Detailed benchmarking tools
- `pha_bands_hz` and `amp_bands_hz` properties for accessing exact frequency bands

### Features
- Unbiased surrogate generation using full range time shifts
- Z-score normalization with permutation testing
- Support for batch processing
- Memory-efficient chunked processing for large datasets
- Automatic precision management (fp16/fp32)
- Rich examples and documentation

[0.5.0]: https://github.com/ywatanabe1989/gPAC/releases/tag/v0.5.0
[0.4.0]: https://github.com/ywatanabe1989/gPAC/releases/tag/v0.4.0
[0.3.0]: https://github.com/ywatanabe1989/gPAC/releases/tag/v0.3.0
[0.2.1]: https://github.com/ywatanabe1989/gPAC/releases/tag/v0.2.1
[0.2.0]: https://github.com/ywatanabe1989/gPAC/releases/tag/v0.2.0
[0.1.0]: https://github.com/ywatanabe1989/gPAC/releases/tag/v0.1.0