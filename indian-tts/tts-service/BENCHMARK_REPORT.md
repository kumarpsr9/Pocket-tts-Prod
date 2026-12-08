# 📊 Indic Tiny TTS: Comprehensive Benchmark & Performance Report
**C++20 vs. Python | CPU vs. GPU | PyTorch vs. ONNX Runtime**

[![Language](https://img.shields.io/badge/Language-C%2B%2B20-00599C?logo=c%2B%2B&logoColor=white)](#)
[![Backend](https://img.shields.io/badge/Engine-ONNX_Runtime_1.31-005CED?logo=onnx&logoColor=white)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14_cu130-EE4C2C?logo=pytorch&logoColor=white)](#)
[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA_Grace_Blackwell_GB10-76B900?logo=nvidia&logoColor=white)](#)
[![Architecture](https://img.shields.io/badge/CPU-ARM_Cortex--X925_@_3.9GHz-0091BD?logo=arm&logoColor=white)](#)

> [!TIP]
> **Interactive Dashboard Available**: An interactive HTML version of this benchmark with live throughput/latency sliders and tab views is available in [BENCHMARK_REPORT.html](./BENCHMARK_REPORT.html).

> [!WARNING]
> **Python RAM figures are not yet comparable to C++.** The Python numbers below came from an earlier version of `benchmarks/run_python_benchmark.py` that ran all three Python configurations in **one process** (with `torch` imported up front, so RSS accumulated across runs) and loaded **only the Telugu model**, whereas the C++ service loads Telugu **and** English. The script now isolates each configuration in its own process and loads both models; the Python RAM column must be re-measured with it before any RAM ratio is quoted. Latency and throughput numbers are unaffected.

---

## 🏆 At a Glance: Winner & Verdict

| Category | Winner | Core Advantage | Key Metric |
| :--- | :---: | :--- | :---: |
| **🏆 Overall Production Winner** | **C++20 ONNX Runtime** | No Python runtime or GIL, 1.2 MB binary, small image | **473.5 MB peak RSS (both models) / 28x RT** |
| **⚡ Raw Compute Speed Winner** | **PyTorch (GPU & CPU)** | Fused ATen kernels | **502.8x RT (16.5 ms)** |
| **📉 Lowest Latency Jitter** | **PyTorch GPU (GB10)** | Tightest p95−p50 at every length | **0.19 – 0.97 ms** |
| **🐳 Container Footprint** | **C++20 ONNX Runtime** | Minimalist deployment image | **~110 MB vs > 5.5 GB** |

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                  THROUGHPUT SPEED COMPARISON (medium text, linear scale)               │
│                                                                                        │
│  PyTorch (GPU GB10)  ██████████████████████████████████████████████████ 502.8x RT      │
│  PyTorch (CPU)       █████████████████████████████████████████████████  490.2x RT      │
│  Python ONNX (CPU)   ████ 40.2x RT                                                      │
│  C++20 ONNX (CPU)    ███ 27.8x RT                                                      │
│  Real-Time Baseline  ▏ 1.0x RT (Threshold)                                             │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📈 Visual Benchmark Summary

![Indic Tiny TTS Benchmark Plot](./tts_benchmark_plot.png)

---

## 1. Executive Summary & Key Takeaways

1. **Production Footprint (C++20)**:
   - C++20 ONNX loads both the Telugu and English multi-speaker models and peaks at **473.5 MB RSS** across the full benchmark.
   - The compiled standalone C++ binary is **~1.2 MB** with no Python or CUDA dependencies; model load takes **~210 ms**.
   - A fair RAM comparison against Python is pending re-measurement (see the warning above).

2. **Latency & Determinism**:
   - C++20 warm-latency jitter (p95 − p50) is **1.1 ms / 4.4 ms / 6.2 ms** for short / medium / long text.
   - PyTorch (CPU and GPU) is tighter at **≤ 1.1 ms** at every length; Python ONNX is the noisiest at **5.2 – 15.0 ms**.
   - The C++ server has no Python GIL or garbage collector, so concurrent requests are not serialized by the interpreter.

3. **Raw Compute Speed (PyTorch Wins)**:
   - Highly vectorised ATen kernels in PyTorch 2.14 generate an 8.3-second sentence in **16.5 ms** on GPU and **17.0 ms** on CPU.
   - For this small (< 25M parameter) model, **CPU execution matches GPU within 0.4 ms**. At this size, per-step CUDA kernel-launch and synchronization overhead dominates and the GPU's compute advantage is not used. GB10 has unified LPDDR5X memory shared by CPU and GPU, so there is no PCIe host-to-device copy in either case.

---

## 2. Comprehensive Benchmark Matrix

Empirical measurements gathered across 1 cold run + 10 warm iterations on identical hardware:

| Workload & Metric | C++20 ONNX (CPU) | Python ONNX (CPU) | PyTorch (CPU) | PyTorch (GPU GB10) | Winner Badge |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Short Text (~27 chars, 2.12s audio)** | | | | | |
| • Cold Start Latency | 153.74 ms | 101.59 ms | 433.20 ms | **17.25 ms** | ⚡ PyTorch GPU |
| • Warm Latency (Mean) | 77.24 ms | 102.60 ms | 14.88 ms | **14.48 ms** | ⚡ PyTorch GPU |
| • Warm Latency (p50) | 77.15 ms | 101.02 ms | 14.70 ms | **14.45 ms** | ⚡ PyTorch GPU |
| • Warm Latency (p95) | 78.23 ms | 113.15 ms | 15.75 ms | **14.64 ms** | ⚡ PyTorch GPU |
| • Jitter (p95 − p50) | 1.08 ms | 12.13 ms | 1.05 ms | **0.19 ms** | ⚡ PyTorch GPU |
| • Real-Time Factor (RTF) | 0.0364 | 0.0483 | 0.0070 | **0.0068** | ⚡ PyTorch GPU |
| • Throughput Multiplier | 27.48x | 20.69x | 142.63x | **146.54x** | ⚡ PyTorch GPU |
| **Medium Text (~108 chars, 8.31s audio)** | | | | | |
| • Cold Start Latency | 306.62 ms | 284.88 ms | 42.26 ms | **17.87 ms** | ⚡ PyTorch GPU |
| • Warm Latency (Mean) | 298.43 ms | 206.52 ms | 16.95 ms | **16.53 ms** | ⚡ PyTorch GPU |
| • Warm Latency (p50) | 298.08 ms | 205.83 ms | 16.97 ms | **16.38 ms** | ⚡ PyTorch GPU |
| • Warm Latency (p95) | 302.43 ms | 211.06 ms | 17.31 ms | **16.93 ms** | ⚡ PyTorch GPU |
| • Jitter (p95 − p50) | 4.35 ms | 5.23 ms | **0.34 ms** | 0.55 ms | ⚡ PyTorch CPU |
| • Real-Time Factor (RTF) | 0.0359 | 0.0249 | 0.0020 | **0.0020** | ⚡ PyTorch GPU |
| • Throughput Multiplier | 27.84x | 40.23x | 490.17x | **502.80x** | ⚡ PyTorch GPU |
| **Long Text (~195 chars, 14.86s audio)** | | | | | |
| • Cold Start Latency | 553.67 ms | 381.61 ms | 44.91 ms | **33.40 ms** | ⚡ PyTorch GPU |
| • Warm Latency (Mean) | 512.69 ms | 383.89 ms | 33.18 ms | **32.57 ms** | ⚡ PyTorch GPU |
| • Warm Latency (p50) | 512.14 ms | 382.43 ms | 32.98 ms | **32.39 ms** | ⚡ PyTorch GPU |
| • Warm Latency (p95) | 518.35 ms | 397.38 ms | 33.90 ms | **33.36 ms** | ⚡ PyTorch GPU |
| • Jitter (p95 − p50) | 6.21 ms | 14.95 ms | **0.92 ms** | 0.97 ms | ⚡ PyTorch CPU |
| • Real-Time Factor (RTF) | 0.0361 | 0.0258 | 0.0022 | **0.0022** | ⚡ PyTorch GPU |
| • Throughput Multiplier | 27.73x | 38.71x | 447.86x | **456.21x** | ⚡ PyTorch GPU |
| **Resource Usage & Overhead** | | | | | |
| • Model Load Time | 208.58 ms | **112.78 ms** | 629.03 ms | 283.84 ms | ⚡ Python ONNX |
| • Process Peak RAM (RSS) | 473.5 MB *(both models)* | 2,083.9 MB † | 1,753.4 MB † | 1,783.8 MB † | Pending re-measurement |
| • GPU VRAM | **0 MB** | **0 MB** | **0 MB** | 146.5 MB | Tie (CPU configs) |
| • Binary / Dependency Footprint | **~1.2 MB binary** | ~180 MB | ~2.5 GB | > 5.5 GB | 🏆 C++20 ONNX |

† Measured with the earlier shared-process script, Telugu model only: not comparable to the C++ figure. Re-run `benchmarks/run_python_benchmark.py` (now one process per configuration, both models loaded) to replace these values.

> **Percentile note:** with N = 10 warm runs, `bench_cpp` reports p95 as the slowest run, while the Python script uses NumPy's interpolated p95. That makes C++ jitter look slightly worse than an identical distribution would in Python.

---

## 3. Decision Architecture: Which Engine to Choose?

```mermaid
flowchart TD
    A["Target Use Case"] --> B{"Is it a Real-Time Voice Bot / API?"}
    B -- "YES" --> C["C++20 ONNX Runtime (CPU)"]
    C --> C1["✔ No Python runtime / GIL\n✔ 1.2MB Binary\n✔ ~110MB Image\n✔ 28x Real-Time"]

    B -- "NO" --> D{"Is it Batch Rendering / Offline Farm?"}
    D -- "YES" --> E["PyTorch GPU (CUDA GB10)"]
    E --> E1["✔ 502x Real-Time\n✔ 16.5ms Latency\n✔ Large Batch Scaling"]

    D -- "NO" --> F{"Edge / IoT / Jetson / Pi?"}
    F -- "YES" --> G["C++20 ONNX Runtime (CPU)"]
    G --> G1["✔ Standalone Executable\n✔ Zero Python Dependencies"]
```

---

## 4. Hardware & Benchmark Reproducibility

### System Setup
| Parameter | Value |
| :--- | :--- |
| **System** | NVIDIA Grace Blackwell GB10 Developer Station (`promaxgb10-8525`) |
| **CPU Architecture** | 64-bit ARM (`aarch64`), 20 Physical Cores (Cortex-X925 + Cortex-A725) |
| **CPU Clock** | Scaled 1.38 GHz – 3.90 GHz Boost |
| **GPU Accelerator** | NVIDIA GB10 (CUDA 13.2, Driver 595.91.07) |
| **RAM** | High-Bandwidth Unified LPDDR5X (shared by CPU and GPU) |

### Software Toolchain
| Component | Version |
| :--- | :--- |
| **Compiler** | GNU GCC 13.3.0 (`-std=c++20 -O3 -pthread`) |
| **ONNX Runtime** | 1.31.1 (`libonnxruntime.so.1.31.1`) |
| **Python** | 3.12.3 64-bit |
| **PyTorch** | 2.14.1+cu130 |
| **Audio Specification** | 24,000 Hz, 16-bit Mono Linear PCM (`audio/wav`) |

### Benchmark Workloads
Each configuration was evaluated across 3 Telugu text workloads with 1 cold run followed by 10 warm iterations (female voice, speed 1.1x):
1. **Short Utterance (~27 characters)**: `"నమస్కారం, మీరు ఎలా ఉన్నారు?"` (~2.12 seconds audio)
2. **Medium Sentence (~108 characters)**: `"కృత్రిమ మేధస్సు మరియు సహజ భాషా ప్రాసెసింగ్ సాంకేతికతలు నేడు సమాచార ప్రసారంలో విప్లవాత్మక మార్పులు తెస్తున్నాయి."` (~8.31 seconds audio)
3. **Long Paragraph (~195 characters)**: `"భారతీయ భాషల కోసం రూపొందించబడిన ఈ కృత్రిమ మేధస్సు వాక్ సంశ్లేషణ వ్యవస్థ అత్యంత వేగంగా మరియు తక్కువ వనరులతో పనిచేస్తుంది. ఆధునిక సాంకేతికతలతో ప్రతిధ్వనించే స్పష్టమైన ఉచ్చారణను అందిస్తుంది."` (~14.86 seconds audio)

### Step-by-Step Reproduction
Run from the repository root. Model and library paths are read from `config.onnx.env` (`TELUGU_MODEL_PATH`, `ENGLISH_MODEL_PATH`, `ORT_SEARCH_DIRS`); environment variables override it.
```bash
# 1. Run native C++20 microbenchmark suite
./build.sh
./build/bench_cpp config.onnx.env

# 2. Run Python benchmark suite (PyTorch CPU, GPU, and ONNX — one process each)
python3 benchmarks/run_python_benchmark.py config.onnx.env

# 3. View the interactive HTML dashboard: open BENCHMARK_REPORT.html in a browser
xdg-open BENCHMARK_REPORT.html   # Linux (use `open` on macOS)
```
