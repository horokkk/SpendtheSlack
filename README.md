# Spend the Slack

Measurement code for kernel-config × clock co-tuning of deadline-constrained
inference on a single RTX 5090.

Deadline-bound inference (fixed control period, batch 1) runs *below* the power
wall: the board never reaches its limit, so finishing early buys nothing. This
repository holds the harness used to ask what the unused time is worth in
Joules, and whether the kernel-configuration knob and the clock knob compose.

**Status: work in progress.** Numbers are being re-measured against standard
baselines (cuBLAS / `torch.compile` max-autotune / Triton with split-K). Nothing
here should be read as a result yet.

## Layout

| path | contents |
|---|---|
| `exp0_scripts/` | clock ladder, switch latency, loop-tax probes; preflight gate |
| `oracle_code/`  | energy/latency oracle sweeps (`exp0h`, `exp0j`, `exp0k`) |
| `olive2/`       | current campaign: guard library, cold-L2 census, memory-axis factorial, 5-arm floor diagnostic |

### `olive2/` in detail

- `exp0_guard.sh` — shared guard library. Multi-signal idle detection
  (utilisation, power, memory, process count) sampled over time, forensics dump,
  one-shot GO-token gate, and mid-run early abort on a new PID or memory jump.
  Telemetry alone is not sufficient to tell whether a shared GPU is in use, so
  the GO token is operator-issued.
- `exp0v_floor5.py` — 5-arm floor diagnostic: empty kernel / `torch.matmul` /
  `torch.compile(max-autotune)` / our 144-config Triton / Triton with split-K
  over 360 configs, plus CUDA-graph replay. Decides whether an observed latency
  floor is instrument overhead, configuration-space deficiency, or physics.
- `exp0sc_cold.py` — cold-L2 census: warm, rotating-buffer, and explicit-flush arms.
- `exp0sd_mem.py` — memory-axis factorial over layout, padding, and tile scatter.
- `exp0s_survey.py` — the configuration-space survey harness.

## Measurement protocol

Energy comes from the NVML total-energy counter, read tick-aligned: kernels are
dispatched continuously for a 0.6 s window and only counter-change timestamps
are recorded, following Kernel Tuner's `NVMLContinuousObserver`. The batch size
is scaled per kernel (`bn = max(48, 6000/us)`) to hold GPU duty above 98%, since
a fixed batch leaves gaps that scale with kernel speed and bias fast
configurations' power downward. Latency is CUDA-event timed; each point is the
median of three windows.

`power.draw` on this board is a moving average and is not usable for phase-level
attribution.

## Running

GPU clock locking needs `sudo nvidia-smi`. Pass the password through the
environment; never hard-code it:

```sh
export LGC_PASS='...'          # or configure NOPASSWD:/usr/bin/nvidia-smi
bash olive2/run_exp0v.sh
```

Runners block until an operator creates the GO token (for example
`touch ~/GO_EXP0V`), then verify the GPU is idle before launching.
