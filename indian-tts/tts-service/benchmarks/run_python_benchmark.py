"""Python comparison benchmark (PyTorch CPU, PyTorch GPU, Python ONNX Runtime).

Each configuration runs in its own child process so its peak RSS is not
inflated by earlier configurations or by importing torch when it is not needed.
Like the C++ TTSService, every configuration loads BOTH the Telugu and English
models, then benchmarks Telugu synthesis.

Model paths are read from the config env file (default: config.onnx.env),
with environment variables taking precedence, same as the C++ binaries.

Usage (from the repo root):
    python3 benchmarks/run_python_benchmark.py [config.env]
"""
import os
import resource
import subprocess
import sys
import time

SUITES = {
    "pytorch-cpu": "Python PyTorch (CPU)",
    "pytorch-gpu": "Python PyTorch (GPU - CUDA)",
    "onnx-cpu": "Python ONNX Runtime (CPU)",
}

TESTS = [
    ("Short (~27 chars)", "నమస్కారం, మీరు ఎలా ఉన్నారు?"),
    ("Medium (~108 chars)", "కృత్రిమ మేధస్సు మరియు సహజ భాషా ప్రాసెసింగ్ సాంకేతికతలు నేడు సమాచార ప్రసారంలో విప్లవాత్మక మార్పులు తెస్తున్నాయి."),
    ("Long (~195 chars)", "భారతీయ భాషల కోసం రూపొందించబడిన ఈ కృత్రిమ మేధస్సు వాక్ సంశ్లేషణ వ్యవస్థ అత్యంత వేగంగా మరియు తక్కువ వనరులతో పనిచేస్తుంది. ఆధునిక సాంకేతికతలతో ప్రతిధ్వనించే స్పష్టమైన ఉచ్చారణను అందిస్తుంది."),
]


def load_config(env_file):
    cfg = {}
    if os.path.isfile(env_file):
        with open(env_file, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if "=" not in line:
                    continue
                key, val = (s.strip() for s in line.split("=", 1))
                if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
                    val = val[1:-1]
                cfg[key] = val
    get = lambda k, d: os.environ.get(k) or cfg.get(k) or d
    return get("TELUGU_MODEL_PATH", "models/telugu"), get("ENGLISH_MODEL_PATH", "models/english")


def peak_rss_mb():
    # ru_maxrss: kilobytes on Linux, bytes on macOS. Same metric as src/bench.cpp.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024


def run_suite(suite, te_path, en_path):
    import numpy as np

    sys.path.insert(0, te_path)
    sys.path.insert(0, en_path)

    is_cuda = suite == "pytorch-gpu"
    if suite == "onnx-cpu":
        from indic_tiny_tts import TinyTTSOnnx
        load = lambda p: TinyTTSOnnx.from_pretrained(p)
        sync = lambda: None
    else:
        import torch
        from indic_tiny_tts import TinyTTS
        if is_cuda and not torch.cuda.is_available():
            print(f"[!] Skipping {SUITES[suite]}: CUDA not available")
            return
        device = "cuda" if is_cuda else "cpu"
        load = lambda p: TinyTTS.from_pretrained(p, device=device)
        sync = torch.cuda.synchronize if is_cuda else (lambda: None)

    print(f"\n{'=' * 60}\n  Benchmark: {SUITES[suite]}\n{'=' * 60}")

    t0 = time.perf_counter()
    te_model = load(te_path)
    _en_model = load(en_path)  # loaded for RAM parity with the C++ service
    t_init = (time.perf_counter() - t0) * 1000.0
    vram_init = (torch.cuda.memory_allocated() / (1024 * 1024)) if is_cuda else 0.0
    print(f"[*] Load Time (both models): {t_init:.2f} ms | Peak RSS: {peak_rss_mb():.1f} MB"
          + (f" | VRAM: {vram_init:.1f} MB" if is_cuda else ""))

    infer = lambda text: te_model.synthesize(text, voice="female", speed=1.1)

    for label, text in TESTS:
        print(f"\n--- Testing: {label} ---")

        sync()
        t0 = time.perf_counter()
        wav = infer(text)
        sync()
        cold_ms = (time.perf_counter() - t0) * 1000.0
        dur_s = len(wav) / 24000.0
        print(f"  Cold Run: {cold_ms:.2f} ms | Audio Duration: {dur_s:.2f} s | RTF: {(cold_ms / 1000.0) / dur_s:.4f}")

        times = []
        for _ in range(10):
            sync()
            t0 = time.perf_counter()
            infer(text)
            sync()
            times.append((time.perf_counter() - t0) * 1000.0)

        times.sort()
        mean = float(np.mean(times))
        p50 = float(np.percentile(times, 50))
        p95 = float(np.percentile(times, 95))
        rtf = (mean / 1000.0) / dur_s

        print("  Warm Runs (N=10):")
        print(f"    Min:  {times[0]:.2f} ms")
        print(f"    Mean: {mean:.2f} ms")
        print(f"    p50:  {p50:.2f} ms")
        print(f"    p95:  {p95:.2f} ms")
        print(f"    Max:  {times[-1]:.2f} ms")
        print(f"    RTF:  {rtf:.4f} ({1.0 / rtf:.2f}x Real-Time)")
        print(f"    Throughput: {dur_s / (mean / 1000.0):.2f} audio sec/sec")

    print(f"\n[*] Peak RSS: {peak_rss_mb():.1f} MB"
          + (f" | Peak VRAM: {torch.cuda.max_memory_allocated() / (1024 * 1024):.1f} MB" if is_cuda else ""))


def main():
    args = sys.argv[1:]
    if args and args[0] == "--suite":
        suite, env_file = args[1], (args[2] if len(args) > 2 else "config.onnx.env")
        run_suite(suite, *load_config(env_file))
        return

    env_file = args[0] if args else "config.onnx.env"
    failed = False
    for suite in SUITES:
        # Fresh interpreter per configuration => independent peak RSS.
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), "--suite", suite, env_file])
        failed |= rc != 0
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
