<p align="center">
  <img src="assets/banner.png" alt="KLM-1.6-V5 Engine Banner" width="100%" />
</p>

<h1 align="center">KLM-1.6-V5 — Pure-C11 + CUDA Engine</h1>

<p align="center">
  Zero-dependency pure-C11 inference engine for <strong>KLM-1.6-V5</strong> (99M Hybrid DeltaNet-2 + GQA) with native <code>web_search</code> grounding, constrained tool-name guards, embedded QuickJS sandbox, and dynamic <code>-cuda</code> CUDA Graphs.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="Apache-2.0" />
  <img src="https://img.shields.io/badge/RAM-75.6%20MB%20(Q4)-10b981.svg" alt="75.6 MB RAM" />
  <img src="https://img.shields.io/badge/VRAM-86.9%20MB%20(-cuda)-0ea5e9.svg" alt="86.9 MB VRAM" />
  <img src="https://img.shields.io/badge/Decode-121--169.5%20tk%2Fs-6366f1.svg" alt="121-169.5 tk/s" />
  <a href="https://huggingface.co/isolatedstudios/KLM-1.6-V5"><img src="https://img.shields.io/badge/Weights-Hugging%20Face%20V5-ffcc00.svg" alt="HF V5 Weights" /></a>
</p>

<p align="center">
  <strong>Branches:</strong>
  <a href="https://github.com/xisolatedev/KLM-1.6/tree/V3">V3</a> ·
  <a href="https://github.com/xisolatedev/KLM-1.6/tree/V4">V4</a> ·
  <strong>V5 (This Branch)</strong> ·
  <a href="https://huggingface.co/spaces/isolatedstudios/KLM-1.6-WebGPU">Browser Playground</a> ·
  <a href="https://huggingface.co/isolatedstudios/KLM-1.6-V5">HF Weights</a>
</p>

---

## Highlights

- **Native Pure-C `web_search` (`klm_http.c`):** Uses `WinHTTP` (Windows) or `libcurl` (Linux/macOS) with 5s timeout, 256 KB max response freed immediately, HTML stripping, zero-key Wikipedia + DuckDuckGo Lite fallback, optional `--search-url` SearXNG, and `--offline` / `--mock-search` deterministic modes.
- **Constrained `<tool_call>` Guard:** Validates emitted tool names strictly against registered tools (`0/5` builtin+custom hijacks), adds context-aware JS error hints, hard 2-retry cap, runaway-list terminator, and `> 75%` auto context compaction.
- **6 Built-In Tools + Custom JSON:** `big_calculator`, `run_javascript` (embedded QuickJS, 4 MB / 500 ms sandbox), `web_search`, `run_command`, `read_file`, `http_get`, plus custom OpenAI/JSON tool files (`--tools builtin,custom_tools.json`).
- **Dynamic `-cuda` GPU Acceleration:** Loads `nvcuda.dll` / `libcuda.so.1` dynamically with embedded forward-compatible PTX (`sm_61+`) and CUDA Graphs (1 launch/token). **No CUDA Toolkit required to run!**

## Build

```powershell
# Windows (Clang / Visual Studio LLVM)
.\build.bat
```

```bash
# Linux / macOS / WSL (Clang or GCC)
./build.sh
# or: make
```

## Quick Start

```bash
# 1. Download KLM-1.6-V5 Q4 (72.4 MB)
hf download isolatedstudios/KLM-1.6-V5 klm-1.6-v5-Q4.gguf --local-dir .

# 2. Chat on CPU (< 81 MB Peak RSS @ ctx=4096, 121-169.5 tk/s)
./klm_v5 -m klm-1.6-v5-Q4.gguf --chat --ctx 4096 --tools builtin

# 3. Chat on NVIDIA GPU (-cuda, 86.9 MB VRAM)
./klm_v5 -m klm-1.6-v5-Q4.gguf -cuda --chat --ctx 4096 --tools builtin

# 4. Private SearXNG web_search or air-gapped offline mode
./klm_v5 -m klm-1.6-v5-Q4.gguf --chat --ctx 4096 --tools builtin --search-url http://127.0.0.1:8080
./klm_v5 -m klm-1.6-v5-Q4.gguf --chat --ctx 4096 --tools builtin --offline

# 5. Combine built-in tools with your own custom JSON tools
./klm_v5 -m klm-1.6-v5-Q4.gguf --chat --ctx 4096 --tools builtin,tests/custom_tools.json
```

See **[`tests/README.md`](./tests/README.md)** for a complete guide on creating custom JSON tools.

## Verified Metrics (`klm-1.6-v5-Q4.gguf`)

| Metric | Result |
| :--- | :---: |
| Disk Size (Q4 / Q8_0 / BF16) | `72.4 MB` / `110.8 MB` / `198.8 MB` |
| CPU Peak RSS (`ctx=4096`) | **`75.6 MB`** *(80.5 MB max w/ QuickJS + Search)* |
| GPU VRAM (`-cuda`, Q4) | **`86.9 MB`** |
| CPU Prefill / Decode (6T, Q4) | **`154.3 tk/s`** / **`121.3–169.5 tk/s`** |
| Grounded QA (`N=50`, `+web_search`) | **`100.0%`** *(vs `8.0%` no-search)* |
| `smol-smoltalk` Fluency PPL | **`5.0508`** *(best of all versions)* |
| GSM8K No-Tools (`N=200`, `temp=0.7`) | **`15.0%`** *(Diag 6 `+Tools`: **`30.0%`**)* |
| Automated Verification Gates | **`13 / 14 PASS`** |

Raw evaluation data is in [`./metrics/`](./metrics/).
