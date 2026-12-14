#!/usr/bin/env python3
# stx-allow-file: STX-S001,STX-S003  (reason: standalone timing harness for a bare gpac+tensorpac env on HPC nodes; gPAC does not depend on scitex)
"""Per-window timing of gPAC (GPU) and TensorPAC (CPU) at NeuroVista settings.

Workload (one window = one call):
    16 channels x 60 s x 400 Hz (24,000 samples), 25 phase bands in 2-30 Hz,
    25 amplitude bands in 60-180 Hz, Tort MI, 200 amplitude block-swap
    surrogates, z-score against the surrogates.

The SAME 25 + 25 band edges are given to both packages (taken from gPAC's
band generator), both use Tort MI with 18 phase bins, and both use the
"swap amplitude time blocks" surrogate (TensorPAC idpac=(2, 2, 4)). What
cannot be matched is documented in the output JSON ("not_matched").

Timing is value-independent (it depends on shapes, band and surrogate counts),
so the input is seeded Gaussian noise of the production shape.

gPAC timings are split into:
    init_s       construct PAC and move it to the device
    warmup_s     first forward call (CUDA context / kernel selection)
    h2d_s        host -> device copy of the window (synchronised)
    compute_s    forward pass incl. 200 surrogates (synchronised)
    d2h_s        device -> host copy of pac, pac_z
TensorPAC timings: init_s, warmup_s (first filterfit), compute_s.

Usage
-----
    python bench_gpac_vs_tensorpac.py --backend gpac --repeats 10 --out gpac.json
    python bench_gpac_vs_tensorpac.py --backend tensorpac --repeats 3 \
        --n-jobs 32 --out tensorpac.json
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import time

import numpy as np

FS = 400.0
N_CHANNELS = 16
DURATION_S = 60.0
SEQ_LEN = int(FS * DURATION_S)
PHA_RANGE_HZ = (2.0, 30.0)
AMP_RANGE_HZ = (60.0, 180.0)
N_BANDS = 25
N_PERM = 200
SEED = 42
N_BINS = 18


def make_window(seed=SEED):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((N_CHANNELS, SEQ_LEN)).astype(np.float32)


def band_edges():
    """Band edges exactly as gPAC generates them for the NeuroVista call."""
    from gpac.core._BandPassFilters._StaticBandPassFilter import (
        StaticBandPassFilter,
    )

    filt = StaticBandPassFilter(
        fs=FS,
        pha_range_hz=PHA_RANGE_HZ,
        amp_range_hz=AMP_RANGE_HZ,
        pha_n_bands=N_BANDS,
        amp_n_bands=N_BANDS,
    )
    return (
        filt.pha_bands_hz.cpu().numpy().astype(np.float64),
        filt.amp_bands_hz.cpu().numpy().astype(np.float64),
    )


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def hardware(n_jobs=None):
    import torch

    info = {
        "hostname": platform.node(),
        "cpu_model": cpu_model(),
        "cpu_count_os": os.cpu_count(),
        "cpus_allowed": len(os.sched_getaffinity(0)),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "n_jobs": n_jobs,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu_model=props.name,
            gpu_memory_gb=round(props.total_memory / 1e9, 1),
            cuda=torch.version.cuda,
        )
        try:
            info["nvidia_driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=20,
            ).stdout.strip()
        except Exception:
            info["nvidia_driver"] = "unknown"
    return info


def summarise(values):
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def bench_gpac(repeats, fp16=False):
    import torch
    from gpac import PAC

    assert torch.cuda.is_available(), "gPAC benchmark expects a CUDA device"
    dev = torch.device("cuda:0")
    x_np = make_window()[None]  # (1, 16, 24000), float32 as in NeuroVista

    def sync():
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    pac = (
        PAC(
            seq_len=SEQ_LEN,
            fs=FS,
            pha_range_hz=PHA_RANGE_HZ,
            amp_range_hz=AMP_RANGE_HZ,
            pha_n_bands=N_BANDS,
            amp_n_bands=N_BANDS,
            n_perm=N_PERM,
            fp16=fp16,
            random_seed=SEED,
            device_ids=[0],
        )
        .to(dev)
        .eval()
    )
    sync()
    init_s = time.perf_counter() - t0

    def one_call():
        t_a = time.perf_counter()
        x = torch.from_numpy(x_np).to(dev)
        sync()
        t_b = time.perf_counter()
        with torch.no_grad():
            out = pac(x, compute_distributions=True)
        sync()
        t_c = time.perf_counter()
        pac_np = out["pac"].cpu().numpy()
        z_np = out["pac_z"].cpu().numpy()
        t_d = time.perf_counter()
        assert pac_np.shape == (1, N_CHANNELS, N_BANDS, N_BANDS)
        assert z_np.shape == pac_np.shape
        return t_b - t_a, t_c - t_b, t_d - t_c, out["pac"].dtype

    w_h2d, w_comp, w_d2h, dtype = one_call()
    h2d, comp, d2h = [], [], []
    for _ in range(repeats):
        a, b, c, _ = one_call()
        h2d.append(a)
        comp.append(b)
        d2h.append(c)
    total = [a + b + c for a, b, c in zip(h2d, comp, d2h)]
    return {
        "backend": "gpac",
        "precision": str(dtype),
        "init_s": init_s,
        "warmup_s": w_h2d + w_comp + w_d2h,
        "warmup_parts_s": {"h2d": w_h2d, "compute": w_comp, "d2h": w_d2h},
        "h2d_s": summarise(h2d),
        "compute_s": summarise(comp),
        "d2h_s": summarise(d2h),
        "per_window_total_s": summarise(total),
        "peak_gpu_memory_gb": torch.cuda.max_memory_allocated(dev) / 1e9,
    }


def bench_tensorpac(repeats, n_jobs):
    import tensorpac
    from tensorpac import Pac

    x = make_window().astype(np.float64)  # TensorPAC works in float64
    f_pha, f_amp = band_edges()
    t0 = time.perf_counter()
    # idpac: 2 = Tort MI, 2 = swap amplitude time blocks, 4 = z-score
    p = Pac(
        idpac=(2, 2, 4), f_pha=f_pha, f_amp=f_amp, dcomplex="hilbert", n_bins=N_BINS
    )
    init_s = time.perf_counter() - t0

    def one_call():
        t_a = time.perf_counter()
        out = p.filterfit(
            FS, x, n_perm=N_PERM, n_jobs=n_jobs, random_state=SEED, verbose=False
        )
        t_b = time.perf_counter()
        assert out.shape == (N_BANDS, N_BANDS, N_CHANNELS), out.shape
        return t_b - t_a, out.dtype

    warm, dtype = one_call()
    comp = [one_call()[0] for _ in range(repeats)]
    return {
        "backend": "tensorpac",
        "tensorpac_version": tensorpac.__version__,
        "precision": str(dtype),
        "init_s": init_s,
        "warmup_s": warm,
        "compute_s": summarise(comp),
        "per_window_total_s": summarise(comp),
        "filter": "tensorpac default fir1 (cycle=(3, 6)); gPAC uses a truncated Butterworth IR",
    }


NOT_MATCHED = [
    "Filters: TensorPAC fir1 (cycle=(3,6)) vs gPAC truncated 4th-order Butterworth IR, both zero-phase.",
    "Precision: TensorPAC computes in float64; gPAC in float32 (fp16=False), as in NeuroVista.",
    "Binning: TensorPAC hard bins with bin means; gPAC soft bins (temperature 0.01) with bin sums.",
    "Surrogate cut points are drawn by different RNGs, so z values differ even on equal MI.",
]


def main():
    global N_PERM
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", choices=["gpac", "tensorpac"], required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--n-perm", type=int, default=N_PERM, help="only lower it for smoke tests"
    )
    args = ap.parse_args()
    N_PERM = args.n_perm

    if args.backend == "gpac":
        res = bench_gpac(args.repeats, fp16=args.fp16)
    else:
        n_jobs = args.n_jobs or len(os.sched_getaffinity(0))
        res = bench_tensorpac(args.repeats, n_jobs)
    res["hardware"] = hardware(args.n_jobs)
    res["workload"] = {
        "fs": FS,
        "n_channels": N_CHANNELS,
        "seq_len": SEQ_LEN,
        "pha_range_hz": PHA_RANGE_HZ,
        "amp_range_hz": AMP_RANGE_HZ,
        "n_bands": [N_BANDS, N_BANDS],
        "n_perm": N_PERM,
        "n_bins": N_BINS,
        "seed": SEED,
        "input": "seeded Gaussian noise, production shape",
    }
    res["not_matched"] = NOT_MATCHED
    mean = res["per_window_total_s"]["mean"]
    res["throughput_windows_per_hour"] = 3600.0 / mean
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(
        json.dumps({k: v for k, v in res.items() if k != "not_matched"}, default=str)[
            :2000
        ]
    )


if __name__ == "__main__":
    main()
