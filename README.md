<p align="center">
  <img src="assets/banner.png" alt="KLM-1.6-V3 Banner" width="100%" />
</p>

<p align="center">
  <img src="assets/icon_256.png" alt="KLM-1.6-V3 Icon" width="72" />
</p>

<h1 align="center">KLM-1.6-V3 Engine</h1>

<p align="center">
  <strong>Standalone Pure-C11 + Dynamic CUDA Inference Engine for KLM-1.6-V3</strong><br />
  <sub>Zero runtime dependencies · 75 MB CPU RAM · 121 tk/s · 86.9 MB CUDA VRAM · QuickJS Sandbox &amp; Live Time</sub>
</p>

<p align="center">
  <a href="https://huggingface.co/isolatedstudios/KLM-1.6-V3"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-KLM--1.6--V3-FFD21E.svg" alt="Hugging Face Weights" /></a>
  <img src="https://img.shields.io/badge/Language-Pure%20C11-00599C.svg" alt="Pure C11" />
  <img src="https://img.shields.io/badge/GPU-Dynamic%20CUDA%20(sm__61%2B)-76B900.svg" alt="CUDA" />
  <img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="Apache-2.0" />
</p>

<p align="center">
  <strong>Branches:</strong>
  <strong><code>V3</code> (Current — QuickJS + CodeIO + Live Time)</strong> ·
  <a href="https://github.com/xisolatedev/KLM-1.6/tree/V4"><code>V4</code> (Custom &amp; Parallel Tools, 100% Apache-2.0)</a>
</p>

---

## Highlights

- **Single Zero-Dependency Binary:** Pure C11 with AVX2/FMA/F16C (x86_64) & NEON (ARM64) SIMD and a lock-free `<stdatomic.h>` thread pool.
- **One-Flag NVIDIA GPU (`-cuda`):** Dynamically loads `nvcuda.dll` (Windows) or `libcuda.so.1` (Linux) with embedded PTX (`sm_61+`) and CUDA Graphs — **no CUDA Toolkit installation required**.
- **Built-In Sandboxed QuickJS + 5 Tools:** Includes `big_calculator` (exact BigInt/factorials/modpow), `run_javascript` (ES2023, `4 MB` RAM cap, `500 ms` timeout, zero OS/FS access), `run_command`, `read_file`, and `http_get`, plus live local date/time injection.
- **Tiny Footprint:** Runs `klm-1.6-v3-Q4.gguf` in **`74.95 MB` CPU RAM** (`121 tk/s`) or **`86.9 MB` GPU VRAM** at `--ctx 4096` (supports up to native `32,768` YaRN context).

---

## 1. Build the Engine

Clone the `V3` branch:

```bash
git clone -b V3 --single-branch https://github.com/xisolatedev/KLM-1.6.git klm-v3
cd klm-v3
```

### Windows (PowerShell — Visual Studio LLVM / Clang)

```powershell
.\build.bat
```

### Linux / macOS / WSL (Clang or GCC)

```bash
chmod +x build.sh
./build.sh
# or: make
```

### CMake (Cross-Platform)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

> Output binary: `klm_v3.exe` (Windows) or `./klm_v3` (Linux/macOS).

---

## 2. Download Model Weights

Download the recommended `Q4` file (`72.4 MB`) from **[`isolatedstudios/KLM-1.6-V3`](https://huggingface.co/isolatedstudios/KLM-1.6-V3)**:

```bash
# Recommended: Q4 (72.4 MB disk, 75 MB RAM, 86.9 MB VRAM)
hf download isolatedstudios/KLM-1.6-V3 klm-1.6-v3-Q4.gguf --local-dir .

# Optional: High-precision Q8_0 (110.8 MB) or full BF16 (198.8 MB)
hf download isolatedstudios/KLM-1.6-V3 klm-1.6-v3-Q8_0.gguf --local-dir .
hf download isolatedstudios/KLM-1.6-V3 klm-1.6-v3-BF16.gguf --local-dir .
```

---

## 3. Quick Start

### Interactive Chat (CPU)

```powershell
.\klm_v3.exe -m klm-1.6-v3-Q4.gguf --chat --ctx 4096 --tools builtin
```

### Interactive Chat (NVIDIA GPU with `-cuda`)

```powershell
.\klm_v3.exe -m klm-1.6-v3-Q4.gguf -cuda --chat --ctx 4096 --tools builtin
```

### Benchmark Speed & Memory (`--bench --rss`)

```powershell
.\klm_v3.exe -m klm-1.6-v3-Q4.gguf --ctx 4096 --bench --rss
.\klm_v3.exe -m klm-1.6-v3-Q4.gguf -cuda --ctx 4096 --bench --rss
```

---

## 4. Common CLI Flags

| Flag | Description | Default |
| :--- | :--- | :--- |
| `-m <file.gguf>` | Path to `KLM-1.6-V3` GGUF v3 model file | *(required)* |
| `--chat` | Start interactive multi-turn chat loop | off |
| `-p "<prompt>"` | Single-shot prompt mode | — |
| `-cuda` / `--cuda` | Enable dynamic NVIDIA CUDA GPU backend (`sm_61+`) | CPU |
| `--cuda-device <id>` | Select NVIDIA GPU index (multi-GPU machines) | `0` |
| `--ctx <tokens>` | Context length (`4096` to native `32768`) | `4096` |
| `--threads <N>` | CPU worker threads (lock-free pool) | auto |
| `--tools builtin` | Enable built-in QuickJS + CLI tools | none |
| `--fixed-time` / `--no-time` | Override or disable live system date/time injection | live |
| `--bench --rss` | Measure prefill/decode tok/s and Peak RSS | off |

---

## Hardware & Performance (`ctx=4096`)

| File | Disk Size | CPU Peak RAM | CPU Decode (6T) | `-cuda` VRAM | CPU vs. CUDA Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`klm-1.6-v3-Q4.gguf`** ⭐ | **72.4 MB** | **74.95 MB** | **121 tk/s** | **86.9 MB** | `1.000000` (100% Top-1) |
| `klm-1.6-v3-Q8_0.gguf` | 110.8 MB | 111.36 MB | 103 tk/s | 123.5 MB | `1.000000` (100% Top-1) |
| `klm-1.6-v3-BF16.gguf` | 198.8 MB | 191.16 MB | 74 tk/s | 207.4 MB | `1.000000` (100% Top-1) |

- **Tested Hardware:** Intel Core i7-8850H (6C/12T) · NVIDIA Quadro P3200 (6 GB, Pascal `sm_61`).
- **Full Evaluations & Charts:** See [`isolatedstudios/KLM-1.6-V3`](https://huggingface.co/isolatedstudios/KLM-1.6-V3) or browse [`metrics/`](./metrics/README.md) and [`assets/`](./assets/).

---

<p align="center"><img src="assets/parent_icon_256.png" alt="KLM-1.6" width="40" /></p>

## Repository Layout

```text
├── include/             # Engine headers (format, runtime, tools, CUDA driver & embedded PTX)
├── src/                 # Pure-C11 core (loader, model, SIMD ops, tokenizer, tools, CUDA backend)
├── third_party/quickjs/ # Embedded QuickJS-NG ES2023 sandbox (MIT)
├── tests/               # Gate verification scripts & sample tool configs
├── assets/              # Banner, icons, and benchmark charts
├── metrics/             # Raw JSON/CSV benchmark & hardware results
├── build.bat / build.sh # One-command build scripts (Windows / Linux / macOS)
├── Makefile / CMakeLists.txt
└── LICENSE              # Apache-2.0
```

## License

Apache-2.0 (see [`LICENSE`](./LICENSE)). Embedded JavaScript sandbox by [`quickjs-ng`](https://github.com/quickjs-ng/quickjs) (MIT).
