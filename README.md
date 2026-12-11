<div align="center">

# Gaudi-deepinfer

**High-performance DeepSeek-V4.1-Flash inference on Intel Gaudi2.**

[![Hardware](https://img.shields.io/badge/Hardware-Intel%20Gaudi2%20(HL--225)-0071C5)](https://www.intel.com/content/www/us/en/products/details/processors/ai-accelerators/gaudi.html)
![Stack](https://img.shields.io/badge/Gaudi%20Software-1.24.2-0071C5)
![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash-4D6BFE)
![Parallelism](https://img.shields.io/badge/Parallelism-DP8%20%2B%20EP8-2563EB)
[![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)
![Status](https://img.shields.io/badge/Status-Developer%20Preview-orange)

**English** | [简体中文](README_zh.md) | [Benchmarks](#performance) | [Quick Start](#quick-start)

</div>

Gaudi-deepinfer brings [DeepInfer](https://github.com/deepseek-ai/DeepInfer) to Intel Gaudi2, with an HPU backend for **DeepSeek-V4.1-Flash-1017**. It combines the upstream inference engine with Gaudi-specific low-precision operators, distributed expert execution, long-context prefill, and speculative decoding.

Built around a single node with **8 × Gaudi2 HL-225 (96 GiB HBM per card)**, the project targets practical LLM serving performance without replacing DeepInfer's core scheduling and model execution framework. A separate reference runtime and an exact-mode regression path provide a numerical baseline for ongoing optimization.

> **Developer preview** — all results below are hardware-measured on an 8-card Gaudi2 node (2026-12-11).

## Performance

<div align="center">

| Single-request 32K prefill | Single-request 128K prefill | C128 decode (best hot round) |
| :---: | :---: | :---: |
| **3.290 s** | **13.621 s** | **1,500.65 tok/s** |
| 9,960 input tok/s | 9,623 input tok/s | 2,121.1 steady-state tok/s |

</div>

All results are measured on a single 8-card Gaudi2 node, using Gaudi Software 1.24.2 and DeepInfer **Attention DP8 + MoE EP8 (CP1)**, from source revision `9cc88f1`. No projected or theoretical performance is included.

### Decode — DSpark speculative decoding

| Concurrency | Draft depth (`nextn`) | Step p50 (ms) | Step p90 (ms) | Window tok/s | Steady tok/s | Peak HBM / card |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | **36.9** | 37.5 | 85.61 | 84.6 | 55.98 GiB |
| 8 | 5 | **54.4** | 54.9 | 396.56 | 498.5 | 59.15 GiB |
| 64 | 3 | **93.0** | 94.1 | 1,011.06 | 1,610.3 | 66.92 GiB |
| 128 | 3 | **122.7** | 124.3 | 1,476.63 | 2,076.0 | 69.21 GiB |

The second hot round at C128 reached **1,500.65 window tok/s** and **2,121.1 steady-state tok/s**, with a 122.5 ms median step and zero reported stalls.

**Conditions:** `distinct128` prompt corpus, 128 prompt tokens, up to 128 generated tokens per request, temperature 1.0, top-p 0.95, ignore EOS, `DEEPINFER_HPU_EXACT=0`, native replay enabled. ZOS is enabled at C1–C8 and disabled at C64–C128. Throughputs are aggregate across the node; step latency is the duration of a speculative decode iteration, **not** per-token latency (TPOT). Window and steady-state throughput are distinct metrics; neither includes the entire request lifecycle.

### Prefill — long-context throughput

| Workload | Warm wall time | Input throughput | Peak HBM / card |
| :--- | ---: | ---: | ---: |
| 16K × 8 requests | **9.722 s** | **13,482 tok/s** | 76.86 GiB |
| 32K × 1 request | **3.290 s** | **9,960 tok/s** | 75.85 GiB |
| 128K × 1 request | **13.621 s** | **9,623 tok/s** | 90.06 GiB |

**Conditions:** realistic text, one generated token, warm runs, compact YOCO cache handling, sequence splitting enabled, stock `libhcl.so`, eager pipeline enabled, collective chunk size 4,096. Here 32K = 32,768 and 128K = 131,072 input tokens. Times are warm-run wall times, not cold-start latency or general HTTP serving TTFT.

Single-request 32K prefill is **3.73× faster** than the previous snapshot (12.263 s → 3.290 s), and single-request 128K prefill is **3.99× faster** than the same workload with sequence splitting disabled (54.336 s → 13.621 s).

Full conditions, run IDs and regression results: [Benchmark report](docs/results/wave6-summary-20261211.md) · [Previous snapshot report](docs/results/wave5-summary-20261211.md).

## Why Gaudi-deepinfer?

- **Native DeepInfer integration.** HPU platform support, model loading, scheduler, KV-cache management and the upstream engine run end-to-end on eight Gaudi2 cards.
- **Gaudi-optimized MoE.** Value-preserving MXFP4-to-FP8 conversion for the reference weight path, N256 packed expert layout for fast execution, grouped GEMM, chunked collectives and overlap between shared-expert compute and expert-parallel communication.
- **Long-context prefill.** Gaudi-specific MLA/indexer, compact YOCO cache handling, ZigZag sequence splitting and skew-aware expert execution support the measured 128K workload.
- **Low-overhead decode.** DSpark/DFlash speculative decoding, joint compute/communication graph replay (`Ep8JointReplayPlan` / `Ep8ReplayChain`), SRAM-oriented kernels and adaptive zero-overhead scheduling (ZOS).
- **Correctness-first development.** Separate exact and fast paths, operator-level regression tests and engine-vs-reference logit comparisons. Performance optimizations are evaluated without redefining the exact-mode acceptance criteria.
- **Serving and tooling.** An OpenAI-compatible chat API (streaming and non-streaming), offline smoke tests, benchmark harnesses and per-rank collective diagnostics.

## Architecture

```text
  OpenAI-compatible Chat API / Offline Inference / Benchmarks
                              │
                 DeepInfer Engine & Scheduler
                              │
            DeepSeek-V4.1-Flash model execution
                              │
        ┌─────────────────────┴─────────────────────┐
        │          Gaudi HPU backend                │
        │  MLA / Indexer / KV Cache / Engram / mHC  │
        │  FP8 / MXFP4 MoE / DSpark / DFlash        │
        └─────────────────────┬─────────────────────┘
                              │
        ┌─────────────────────┴─────────────────────┐
        │ Exact / reference    │ Fast / optimized   │
        │ HPU eager + HCCL     │ TPC/MME + N256     │
        │ Numerical regression │ Native graph replay│
        └─────────────────────┴─────────────────────┘
                              │
                  8 × Intel Gaudi2 (HL-225)
                    Attention DP8 · MoE EP8

  gaudi_runtime/ ── independent reference for engine validation
```

The optimized prefill benchmark uses the stock collective library; optimized decode uses a patched native runtime. This is a Gaudi Software/PyTorch-based DeepInfer port, not a bare-metal replacement for SynapseAI.

## Supported configuration

| Component | Validated configuration / status |
| :--- | :--- |
| Accelerator | 8 × Intel Gaudi2 HL-225, 96 GiB HBM each |
| Topology | Single node; DP8 attention, EP8 MoE, CP1 |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash-1017` (text) |
| Software | Gaudi Software 1.24.2; Habana PyTorch 2.13 build; Python 3.12; Ubuntu 24.04 |
| Long context | 128K single-request prefill measured; not a claim of full 128K production service validation |
| Speculative decoding | DSpark/DFlash; tested with `nextn=3` and `5` |
| API | OpenAI-compatible chat completions; separate service and performance validation |

Gaudi3, multi-node execution, other model families and image inputs are not validated configurations.

## Quick Start

### 1. Prepare the Gaudi environment

Install the matching Intel Gaudi driver, firmware and Habana PyTorch environment. See [environment lock](docs/environment-lock.md) and [installation notes](docs/s0-install.md). The reference test host has approximately 503 GiB host RAM and multi-terabyte local storage; these are reference-system specifications, not established minimum requirements. The locked checkpoint alone occupies approximately 510 GB on disk.

```bash
git clone https://github.com/Arthurzxy/Gaudi-deepinfer.git
cd Gaudi-deepinfer

# Point GAUDI_VENV at your installed Habana PyTorch virtual environment.
export GAUDI_VENV="$HOME/habanalabs-venv"
source tools/gaudi/env.sh
hl-smi
```

### 2. Build the HPU engine

```bash
(cd DeepInfer && DEEPINFER_ACCELERATOR=hpu bash build.sh)
```

Keep the Intel-provided PyTorch and Habana plugin versions intact. The HPU build skips CUDA/Ascend vendor builds. Review dependency compatibility before installing into an existing environment.

### 3. Prepare model weights

Download the checkpoint separately; model weights are not included in this repository. The tested model revision is pinned in [model-lock.json](docs/model-lock.json).

```bash
export CHECKPOINT="$HOME/models/DeepSeek-V4.1-Flash-1017"

# Optional: use the repository's locked download and verification helper.
DEST="$CHECKPOINT" bash tools/gaudi/download_model.sh
```

### 4. Run an exact-mode offline smoke test

Start with the stock Gaudi environment, without the native-runtime overlay or speculative decoding:

```bash
DEEPINFER_HPU_EXACT=1 PT_HPU_EAGER_PIPELINE_ENABLE=0 \
  PYTHONPATH="$PWD/DeepInfer${PYTHONPATH:+:$PYTHONPATH}" \
  python tools/gaudi/engine_smoke.py \
    --checkpoint "$CHECKPOINT" --dp 8 --ep 8 --max-tokens 16
```

This exercises the DeepInfer engine directly. For the complete reference comparison, use the conversion and comparison utilities in [tools/gaudi/](tools/gaudi/) and follow the [integration notes](docs/deepinfer-integration.md).

### 5. Run optimized benchmarks

The fast decode profile uses a native-runtime build and a custom TPC kernel library. Set `NATIVE_RUNTIME_ROOT` to an installation containing `build-root/latest/` and `bridge-pkg/habana_frameworks/torch/lib/`; see [env.sh](tools/gaudi/env.sh) and [env_native.sh](tools/gaudi/env_native.sh) for how the libraries are overlaid. The environment helper overlays libraries rather than replacing system-installed Gaudi libraries.

```bash
# Native-runtime decode, low concurrency.
USE_ENV_NATIVE=1 DEEPINFER_HPU_EXACT=0 DEEPINFER_HPU_TPC=1 \
  DSPARK=1 NEXTN=5 PDF_SAMPLING=1 PROMPT_SOURCE=distinct128 \
  PROMPT_TOKENS=128 MAX_TOKENS=128 ROUNDS=3 \
  bash tools/gaudi/run_bench_engine.sh "$CHECKPOINT" c1 c8

# High concurrency: reduce speculative draft depth.
USE_ENV_NATIVE=1 DEEPINFER_HPU_EXACT=0 DEEPINFER_HPU_TPC=1 \
  DSPARK=1 NEXTN=3 PDF_SAMPLING=1 PROMPT_SOURCE=distinct128 \
  PROMPT_TOKENS=128 MAX_TOKENS=128 ROUNDS=3 \
  bash tools/gaudi/run_bench_engine.sh "$CHECKPOINT" c64 c128
```

For long-context prefill, use a clean shell with the stock Gaudi stack (no native overlay):

```bash
USE_ENV_NATIVE=0 ALLOW_EAGER_PIPELINE=1 DEEPINFER_HPU_EXACT=0 \
  DEEPINFER_HPU_TPC=1 DEEPINFER_HPU_NATIVE_REPLAY=0 \
  DEEPINFER_HPU_PREFILL_SEQ_SPLIT=1 DEEPINFER_HPU_N256_PREFILL_FAST=1 \
  DEEPINFER_HPU_PREFILL_COLLECTIVE_CHUNK=4096 \
  NEXTN=0 PROMPT_SOURCE=realistic MAX_TOKENS=1 ROUNDS=3 \
  bash tools/gaudi/run_bench_engine.sh "$CHECKPOINT" p16k p32k1 p128k1
```

The harness writes per-rank traces, run configuration and reports under `$LOG_DIR` (default `$HOME/logs`). Check workloads and metrics against the [benchmark report](docs/results/wave6-summary-20261211.md). Exact numbers depend on the runtime build, cache state and tuning profile in use.

## OpenAI-compatible serving

The repository includes [serve_openai_api.py](tools/gaudi/serve_openai_api.py) and a [daemon launcher](tools/gaudi/start_chat_api.sh). The launcher uses the native-runtime overlay and a bounded, 32K-context service profile. It is intended for a dedicated development node and may create a local rollback tag.

```bash
export DEEPINFER_API_KEY="$(openssl rand -hex 24)"
HOST=127.0.0.1 PORT=8000 CHECKPOINT="$CHECKPOINT" \
  bash tools/gaudi/start_chat_api.sh start

curl http://127.0.0.1:8000/health

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $DEEPINFER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128,"stream":false}'
```

Send the configured API key in an `Authorization: Bearer` header. The server supports both SSE streaming and non-streaming responses. Keep it bound to a trusted interface; production authentication, TLS, isolation and load testing are outside the preview scope. The offline benchmark rates above are not HTTP API service-level guarantees.

## Numerical validation

The benchmark report records the following hardware checks at `9cc88f1`:

| Check | Result |
| :--- | :--- |
| Exact-mode MoE regression | **19/19 passed** |
| Exact-mode attention regression | **59/59 passed** |
| 8-card DeepInfer vs. `gaudi_runtime` | **0/9 greedy-token mismatches**; KL max / mean **0.0 / 0.0** |
| Fast-track text audit | **6/6 cases passed**, covering Chinese, English and Python completion |

Exact-mode results are against the repository's reference runtime on the tested fixture, not a blanket claim of bitwise parity with upstream CUDA or all possible workloads. Fast mode is separately optimized and validated; the text audit is a smoke check, not a comprehensive quality benchmark.

See the [exact regression log](docs/results/s3-exact-regression-v3-20261211.log), the [benchmark report](docs/results/wave6-summary-20261211.md) and the [test utilities](tools/gaudi/).

## Repository guide

| Path | Description |
| :--- | :--- |
| [DeepInfer/](DeepInfer/) | Upstream engine and Gaudi integration |
| [DeepInfer/deepinfer/hpu_ops/](DeepInfer/deepinfer/hpu_ops/) | Gaudi model operators, expert execution and numerical handling |
| [DeepInfer/deepinfer/model_executor/layers/tilelang_ops/hpu/](DeepInfer/deepinfer/model_executor/layers/tilelang_ops/hpu/) | HPU implementations of platform-dispatched operator families |
| [gaudi_runtime/](gaudi_runtime/) | Independent reference runtime and reference serving components |
| [tools/gaudi/](tools/gaudi/) | Setup, weight conversion, smoke tests, benchmarks and API tooling |
| [tests/](tests/) | Reference-runtime and weight-format tests |
| [docs/](docs/) | Integration notes and dependency/version locks |
| [docs/results/](docs/results/) | Hardware benchmark reports and regression logs |

## Roadmap

- [x] Eight-card HPU engine bring-up and end-to-end text generation
- [x] Exact-mode regression against the reference runtime
- [x] DSpark speculative decoding and EP8 native graph replay
- [x] Single-request 128K prefill and C128 decode benchmarks
- [ ] Extend long-context, serving, quality and stability validation across realistic workloads
- [ ] Investigate multi-node scaling and additional Gaudi hardware/model support

## Contributing & acknowledgements

Issues and pull requests are welcome. When reporting performance or numerical behavior, include the model revision, repository commit, Gaudi software version, device topology, precision/mode, benchmark parameters and logs. Keep correctness checks separate from fast-path performance results.

This project builds on [DeepInfer](https://github.com/deepseek-ai/DeepInfer) and draws on [1Cat-vLLM-Gaudi](https://github.com/1CatAI/1Cat-vLLM-Gaudi), [vLLM-Gaudi](https://github.com/vllm-project/vllm-gaudi) and the Intel Gaudi software ecosystem. See [source lock](docs/source-lock.md) for the recorded upstream revisions. [GaudiRT](https://github.com/tracycam/GaudiRT) is a related independent Gaudi2 runtime project; it is not a required runtime dependency of this repository.

## License

This project is released under the [Apache License 2.0](LICENSE). The embedded DeepInfer source retains its own [Apache License 2.0](DeepInfer/LICENSE). Third-party components, external runtime/kernel artifacts and model weights remain subject to their respective licenses.
