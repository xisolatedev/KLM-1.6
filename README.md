<p align="center">
  <img src="assets/banner.png" alt="KLM-1.6-V6 Engine Banner" width="100%" />
</p>

<h1 align="center">KLM-1.6-V6 Pure-C11 Inference Engine</h1>

<p align="center">
  Standalone pure-C11 + dynamic CUDA inference engine for <strong>KLM-1.6-V6</strong> (<strong>64K</strong> context · <strong>255M total / 99M active</strong> 4-expert full-width MoE · <code>Q8_0</code> KV cache · embedded QuickJS · SQLite3 FTS5 memory · Exa/Context7 MCP).
</p>

<p align="center">
  <a href="https://huggingface.co/isolatedstudios/KLM-1.6-V6"><img src="https://img.shields.io/badge/Weights-Hugging%20Face%20V6-ffd21e.svg" alt="HF Weights V6" /></a>
  <img src="https://img.shields.io/badge/License-CC--BY--SA--4.0-blue.svg" alt="CC-BY-SA-4.0" />
  <img src="https://img.shields.io/badge/Context-64K%20(Q8__0%20KV)-0ea5e9.svg" alt="64K Context" />
  <img src="https://img.shields.io/badge/Speed-127.1%20tk%2Fs%20CPU-6366f1.svg" alt="127.1 tk/s" />
  <a href="https://huggingface.co/spaces/isolatedstudios/KLM-1.6-WebGPU"><img src="https://img.shields.io/badge/Demo-Browser%20Playground-10b981.svg" alt="Browser Playground" /></a>
</p>

<p align="center">
  <strong>Branches:</strong>
  <a href="https://github.com/xisolatedev/KLM-1.6/tree/V3">V3</a> ·
  <a href="https://github.com/xisolatedev/KLM-1.6/tree/V4">V4</a> ·
  <a href="https://github.com/xisolatedev/KLM-1.6/tree/V5">V5</a> ·
  <strong>V6 (This Branch)</strong> ·
  <a href="https://github.com/xisolatedev/KLM-1.6/blob/V6/tests/README.md">Custom Tools Guide</a>
</p>

---

## What's New in the `V6` Engine

- **64K Native Context + `Q8_0` KV Cache:** Fused AVX2+F16C group-32 symmetric **`Q8_0` KV cache** (`--kv-type q8_0|f16|f32`) with `-0.037%` PPL delta vs `F16` KV and **`330.55 MB` Peak RSS** at full `--ctx 65536`.
- **Path A 4-Expert MoE Router (`klm_model.c`):** 2-layer Cosine+SiLU+Sigmoid MLP router (`512 → 64 → 4`, exact `F32`), tag-reset turn EMA (`alpha = 0.12`), adaptive confidence `Top-1 / Top-2` convex blend (`tau = 0.65`), and CLI controls (`--moe-mask`, `--force-expert`, `--top2-tau`, `--moe-stats`).
- **Static Prefix Caching (`--cache-prefix`):** Moves `get_current_time` out of the system prompt into a clean JSON tool so the prefix stays 100% static (**`0.67–0.79 ms` restore**).
- **SQLite3 + FTS5 Persistent Memory (`klm_memory.c`):** Built-in `memory_save` and `memory_search` tools backed by `--memory-db <path>` (amalgamation bundled in `third_party/sqlite3/`).
- **Streamable HTTP MCP (`klm_mcp.c`):** Optional `--mcp-exa` (Exa search) and `--mcp-context7` (`lookup_docs`, with `CONTEXT7_API_KEY`) support alongside MediaWiki + DuckDuckGo Lite `web_search` and live Open-Meteo `get_weather`.
- **Safety & Reliability:** `--safe-shell` destructive-command guard (default ON in `--chat`), `<think>` re-entry mask, automatic `E3` router mask when `--tools none`, identical-call non-error loop guard, and Windows UTF-8 console fix.

---

## Build

```bash
# Clone the V6 branch
git clone -b V6 --single-branch https://github.com/xisolatedev/KLM-1.6.git klm-v6
cd klm-v6

# Linux / macOS / MSYS2
./build.sh

# Windows (Clang)
.\build.bat
```

Or use `make` / CMake (`cmake -B build && cmake --build build --config Release`). Zero Python dependencies at runtime; NVIDIA `-cuda` loads `nvcuda.dll` / `libcuda.so` dynamically with no CUDA Toolkit install required.

---

## Run

```bash
# Download the recommended Q4 model (167.0 MB)
hf download isolatedstudios/KLM-1.6-V6 klm-1.6-v6-Q4.gguf --local-dir .

# Interactive chat with QuickJS, live Open-Meteo weather, web_search, clock & SQLite FTS5 memory (<200 MB RSS)
./klm_v6 -m klm-1.6-v6-Q4.gguf --chat --ctx 4096 --tools builtin --memory-db klm_notes.db --cache-prefix

# Full 64K long-context Q8_0 KV mode (330.55 MB measured Peak RSS)
./klm_v6 -m klm-1.6-v6-Q4.gguf --chat --ctx 65536 --kv-type q8_0 --tools none

# Pure E0 reasoning override (20.0% CodeIO = 10/50)
./klm_v6 -m klm-1.6-v6-Q4.gguf --chat --ctx 4096 --tools none --force-expert 0

# Custom JSON tools + Exa/Context7 MCP + local SearXNG
./klm_v6 -m klm-1.6-v6-Q4.gguf --chat --ctx 4096 --tools builtin,tests/custom_tools.json --mcp-exa --mcp-context7
```

---

## Key Measured Results (`klm-1.6-v6-Q4.gguf`, Intel i7-8850H 6T)

| Metric | Measured Value |
| :--- | :--- |
| Disk Size / `ctx=4096` Peak RSS | `166.99 MB` / **`145.10 MB`** (`179.18 MB` w/ tools) |
| `ctx=65536` `Q8_0` KV Peak RSS | **`330.55 MB`** (`-0.037%` PPL delta vs `F16` KV) |
| CPU Decode (`ctx=4096`, 6T) | **`127.08 tk/s`** cool (`88.94 tk/s` sustained warm) |
| Prefix Cache Restore | **`0.67–0.79 ms`** |
| Logit Cosine vs `BF16` | **`0.997635`** (`Q8_0`: `0.999964`) |
| WikiProfile (`+web_search`, `N=50`) | **`78.0%`** *(No-Search: `16.0%`)* |
| CodeIO (`N=50`, greedy) | **`14.0%`** default / **`20.0%`** (`--force-expert 0`) |
| Automated Gates | `12/20` PASS (Gates 1–8, 11, 13, 15, 18) |

See [`metrics/README.md`](metrics/README.md) and the full model card on **[Hugging Face (`isolatedstudios/KLM-1.6-V6`)](https://huggingface.co/isolatedstudios/KLM-1.6-V6)**.

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `src/` | Pure-C11 engine (`main.c`, `klm_loader.c`, `klm_ops.c`, `klm_model.c`, `klm_tokenizer.c`, `klm_tools.c`, `klm_cuda.c`, `klm_http.c`, `klm_mcp.c`, `klm_memory.c`) |
| `include/` | Headers (`klm_format.h`, `klm_runtime.h`, `klm_tools.h`, `klm_cuda.h`, `klm_cuda_ptx.h`, `klm_http.h`, `klm_mcp.h`, `klm_memory.h`) |
| `third_party/` | Embedded `quickjs-ng` (MIT) and `sqlite3` amalgamation w/ FTS5 (Public Domain) |
| `tests/` | `check_gates_v6.py`, `custom_tools.json`, `sensor_tools.json`, and **[`README.md`](tests/README.md)** (custom tool guide) |
| `metrics/` | Exact v6.0 evaluation JSON/CSV & 20-gate verification report |
| `assets/` | Banner and benchmark charts |

---

## License & Attribution

Base model [`MinimaLabs/KLM-1.6-Chat`](https://huggingface.co/MinimaLabs/KLM-1.6-Chat) is **Apache-2.0** ([`LICENSE`](LICENSE)). KLM-1.6-V6 derivative weights and engine updates by **`xisolatedev`** / [`isolatedstudios`](https://huggingface.co/isolatedstudios) are released under **CC-BY-SA-4.0** ([`NOTICE`](NOTICE)).
