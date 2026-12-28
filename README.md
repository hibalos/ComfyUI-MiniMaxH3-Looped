# ComfyUI-MiniMaxH3-Looped

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hibalos/ComfyUI-MiniMaxH3-Looped/blob/main/notebooks/colab_t4_l4_looped_h3.ipynb)

Zero-dependency, low-VRAM ComfyUI custom nodes and ready-to-import workflows for **[ModelsLab/MiniMax-H3-Looped](https://github.com/ModelsLab/MiniMax-H3-Looped) (Looped-H3 v2.1)**.

外部依存ゼロ・低VRAM 対応の **MiniMax-H3-Looped（Looped-H3 v2.1）用 ComfyUI カスタムノード＆ワークフロー集**です。公式パイプラインが BF16 全常駐＋KV で約 133 GiB を必要とする構成に対し、**16GB コンシューマ GPU（RTX 5070 Ti / OCuLink x4）で `1344×768・124f`**、**Google Colab Tesla T4（14.56 GiB VRAM / High-RAM）で `672×384・56f`** の完走を実機確認しています。

![Colab T4 Pure Singularity V3 INT8 — Looped OFF vs R=2 vs R=3](assets/colab_t4_3up_preview.jpg)
*Pure official `Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors` running on Google Colab Tesla T4 (`14.56 GiB` VRAM, High-RAM, `672×384`, Seed 42).*

---

## Key Features / 主な特徴

- **Zero external dependencies / 外部依存ゼロ**: Uses only stock ComfyUI + PyTorch + `safetensors` + `numpy`. No `ComfyUI-piFlow`, `lakonlab`, `diffusers`, or `flash_attn` required.
- **Tiny download (0.55 GiB) / 最小差分 0.55 GiB のみ**: Reuses your existing MiniMax H3 / Singularity V3 INT8 (or BF16/FP8/GGUF) DiT, Qwen3-VL text encoder, and VAEs. No 79 GiB re-download.
- **Universal GPU & format support / 幅広い環境・量子化形式に対応**:
  - **Modality-Split Per-Head-Channel INT8 KV Cache**: Protects Text/Reference tokens in full compute dtype while compressing only Video KV to 1 byte/element (`torch.int8`, ~41 dB SQNR), working natively on **Colab T4 (SM75)** through **Blackwell (SM120)** without FP8 kernel requirements.
  - **Residual-Branch LoRA + 4096-row Chunked SwiGLU**: Preserves INT8 ConvRot base weights without re-quantization loss, prevents silent `fc2` hook bypass on `comfy.ops.linear_input_act`, and reduces MLP peak activation buffer from ~1.01 GiB to ~224 MiB.
  - **FP32 Reductions Throughout**: All loop RMS normalizations, AnchorMix, per-head Gated XSA projections, and `carry_step1` Audio Tail math accumulate in FP32 to prevent FP16 overflow on Turing GPUs (Colab T4).
  - **Standalone Clean Audio Tail**: `MiniMaxH3CleanAudioTail` works with **zero adapters** on any MiniMax H3 / Singularity V3 checkpoint (both `carry_step1` rewind and `v2a_fresh` video-to-audio modes).

---

## Install / 導入手順

Requires recent **ComfyUI** with native MiniMax H3 AV support (`comfy/ldm/minimax/model.py` + `LTXVSeparateAVLatent` / `LTXVConcatAVLatent`).

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/hibalos/ComfyUI-MiniMaxH3-Looped.git
```

Restart ComfyUI — no `pip install` needed.

### Download only the 0.55 GiB adapters / 最小差分（0.55 GiB）の取得

Run from your `ComfyUI/` root directory (standard library only, skips existing files):

```bash
python -c "import pathlib,urllib.request as u; root=pathlib.Path('models/minimax_h3_looped'); files=['looped_adapter/looped_h3_adapter.safetensors','looped_adapter/looped_h3_config.json','pih3_step23_aligned/diffusion_pytorch_model.safetensors']; [(p.parent.mkdir(parents=True,exist_ok=True),u.urlretrieve('https://huggingface.co/ModelsLab/MiniMax-H3-Looped/resolve/ecce188ad9ad3c24bf31d79094a7b782ba6aa8c4/'+f,str(p)+'.part'),pathlib.Path(str(p)+'.part').replace(p)) for f in files if not (p:=root/f).exists()]"
```

Or with `huggingface-cli` / `hf`:

```bash
hf download ModelsLab/MiniMax-H3-Looped \
  --revision ecce188ad9ad3c24bf31d79094a7b782ba6aa8c4 \
  --include "looped_adapter/*" "pih3_step23_aligned/*" \
  --local-dir models/minimax_h3_looped
```

Adapters are also auto-discovered if placed under `models/loras/` or `models/diffusion_models/`.

### Base Models / ベースモデル（既存のものを使用可）

- **Base DiT**: [`Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors`](https://huggingface.co/ModelsLab/MiniMax-H3-Looped) (19.53 GiB, exact upstream Singularity V3 INT8 ConvRot) — or other MiniMax H3 AV checkpoints for Audio Tail only.
- **Text Encoder**: [`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3) (25.28 GiB, works on all GPUs from T4 to Blackwell; Blackwell GPUs can also use `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` 14.61 GiB).
- **VAEs**: `minimax_h3_video_vae_fp16.safetensors` (4.85 GiB) or `minimax_h3_video_vae_int8_convrot.safetensors` (2.62 GiB) + `minimax_h3_audio_vae_fp32.safetensors` (0.56 GiB).

---

## Ready-to-Import Workflows / 同梱ワークフロー

Drag and drop any JSON from [`workflows/`](workflows/) into ComfyUI (batch size `1`, `24 fps`, frame count `17k+5` such as `56` / `124`, width/height divisible by `32`):

| Workflow | Adapters Needed | Description (EN) | 説明 (JA) |
|---|---|---|---|
| [`01_audio_tail_only_lowvram.json`](workflows/01_audio_tail_only_lowvram.json) | **None (0 B)** | Generate clean stereo audio for any existing video (`v2a_fresh`). | 既存動画に音声を新規生成（差分ファイル不要）。 |
| [`02_hybrid_pih3_audio_tail.json`](workflows/02_hybrid_pih3_audio_tail.json) | `pih3_step23_aligned` (0.47 GiB) | **Fast Hybrid (Looped OFF)**: Stage 1 Base Singularity → Stage 2 pi-H3 → Clean Audio Tail. | **高速 Hybrid（Looped なし）**：前半 Base＋後半 pi-H3＋Clean Audio Tail。 |
| [`03_looped_h3_full_lowvram.json`](workflows/03_looped_h3_full_lowvram.json) | Both (0.55 GiB) | **Full Looped-H3 v2.1**: Stage 1 Looped Core (`R=2` or `R=3`) → Stage 2 pi-H3 → Clean Audio Tail → Grain Stabilize. | **Looped-H3 フル構成**：前半 Looped（R=2/3）＋後半 pi-H3＋Audio Tail＋Grain Stabilize。 |

**Google Colab Notebook**: [`notebooks/colab_t4_l4_looped_h3.ipynb`](notebooks/colab_t4_l4_looped_h3.ipynb) (verified on Colab Tesla T4 High-RAM; also suitable for L4 / A100).

---

## Port Verification & Real Hardware Benchmarks / 移植検証と実機ベンチマーク

### 1. Gate 0 — Numerical Parity vs Upstream Algorithm (CPU FP32, 16/16 PASS)

Run `python -B custom_nodes/ComfyUI-MiniMaxH3-Looped/tests/test_cpu_parity.py`:

| Check | Measured Result |
|---|---|
| Zero-adapter identity (`R=1`) | Relative L2 `2.36e-8` (max abs `2.38e-7`) |
| Full Looped Core (`R=3`, Core+Recur LoRA, RAM, Audio RAM, AnchorMix, XSA, SwiGLU) | Relative L2 **`1.24e-7`** vs reference `adapter.py` |
| `pi-H3` Aligned (`residual_branch`, 57 replacements + 150 rank-64 LoRAs incl. `fc1` swap & explicit `fc2`) | Relative L2 **`5.54e-8`** |
| Clean Audio Tail (4-step `carry_step1` `4/13` unscaling + frozen VT KV) | Max Relative L2 **`1.06e-7`** vs reference `pipeline.py` |
| Modality-Split Per-Head-Channel `int8` KV (8,192 tokens) | **`40.92 dB` SQNR** (Text/Ref kept lossless) |
| Variable-step AB2 solver | Observed convergence order **`1.958`** |
| Simulated FP16 (Colab T4) | **0 NaN / 0 Inf** across all modes |
| Official safetensors header compatibility | **422 + 357 tensors**, 0 missing / 0 extra / 0 shape errors |

### 2. Real GPU Verification (Single-Seed Case Study: Seed 42, Same Prompt & `GrainStabilize=0.85`)

- **Local 16 GB Consumer GPU (RTX 5070 Ti 16 GB via OCuLink Gen4 x4, `1344×768`, `124 frames` / 5.17s, Singularity V3 INT8 community merge, NVML peak VRAM)**:
  - `Looped OFF (Base → pi-H3 + Tail)`: Phase 1 `127.85s`, Tail (`proxy_gpu_int8 384p`, 12-step Euler) `48.14s` *(first cold run)* / `~36.2s` *(warm)*, Peak `15,319 MiB`.
  - `Looped ON R=2`: Phase 1 **`133.11s` (+4.1% vs OFF)**, Tail `36.32s`, Peak `15,311 MiB`.
  - `Looped ON R=3`: Phase 1 `150.54s` (+17.7% vs OFF), Tail `36.19s`, Peak `15,301 MiB`.
  - Audio Tail (`proxy_gpu_int8 384p`) lowered 20–300 Hz low-band rumble by **~28.5 dB** (`-32.6 → -61.2 dBFS`), lowered p10 silence floor from `-33.5 → -55.1 dBFS`, and increased active-vs-quiet 300 Hz–12 kHz contrast by **+8.0 dB** (`r = 0.89`), while also reducing overall absolute loudness (~12–14 dB RMS / lower peak).
- **Google Colab Tesla T4 (`14.56 GiB` VRAM, SM75, High-RAM 50 GiB, `672×384`, `56 frames` generated, pure official `Singularity V3` INT8, PyTorch peak allocated VRAM)**:
  - `Looped OFF (Base → pi-H3 + Tail)`: Phase 1 `96.81s`, Tail (`gpu_int8`, 12-step Euler) `49.05s`, Peak `12,831 MiB` alloc.
  - `Looped ON R=2`: Phase 1 **`101.41s` (+4.8% vs OFF)**, Tail `49.50s`, Peak `13,240 MiB` alloc.
  - `Looped ON R=3`: Phase 1 `115.44s` (+19.2% vs OFF), Tail `49.35s`, Peak `13,333 MiB` alloc.
  - All 4 conditions completed with **0 OOM and 0 NaN/Inf**.

> **Honest Practical Notes / 実測に基づく注意点**:
> - In our single-seed tests (`Seed 42`), **`R=2`** delivered nearly all of the framing/structure stability gains over `Looped OFF` for only **+4–5% Phase 1 runtime** (`R=3` showed diminishing visual returns for +18–19% runtime).
> - Clean Audio Tail **re-synthesizes** audio from Step 1 latents rather than applying a post-hoc denoise filter; while low-frequency rumble drops dramatically, absolute loudness is also quieter (apply linear normalization if matching loudness with non-Tail clips).
> - Single-seed, single-prompt benchmarks verify functional porting and low-VRAM feasibility rather than statistical superiority across all prompts.

---

## Hardware & Low-VRAM Guide / 環境別推奨設定

| Hardware | Recommended `kv_mode` | `proxy_short_edge` | `mlp_chunk_tokens` | Notes |
|---|---|---:|---:|---|
| **Colab T4** (14.56 GiB VRAM, **High-RAM 50 GiB**) | `gpu_int8` (≤384p) / `proxy_gpu_int8` | `256–384` | `4096` | Verified end-to-end (`672×384×56f`). Standard 12.7 GiB RAM T4 cannot hold 25 GiB TE + 19.5 GiB DiT; use High-RAM or L4. |
| **Colab L4 / RTX 24 GB** | `auto` / `proxy_gpu_int8` | `384–480` | `4096` | Good headroom for `960×544` or `1344×768` with proxy INT8 KV. |
| **RTX 12–16 GB (incl. OCuLink x4 eGPU)** | `proxy_gpu_int8` (`auto`) | `384` (or `480` for speech) | `4096` | Verified at `1344×768×124f`. Avoid `cpu_*` on x4 links due to PCIe transfer time. |
| **RTX 32–48 GB** | `gpu_int8` / `gpu_fp8` | `0` (full-res) | `4096` | Full-resolution Modality-Split 1-byte KV (~25.4 GiB at 768p 124f). |
| **80–96 GB (RTX PRO 6000 / H100 / B200)** | `gpu_bf16` + `precision_mode=w8a16` | `0` (full-res) | `4096` | Full-resolution lossless BF16 KV (~50.4 GiB) + INT8 resident W8A16 DiT (~70.6 GiB total). |

---

## Nodes Reference / 全 5 ノード概要

1. **`MiniMax H3 Looped 4-Step Sigmas`** (`MiniMaxH3LoopedSigmas`): Outputs exact `U_PIH3_4STEP = [1, 5/7, 3/7, 1/7, 0]` (`shift=12.0`) split into `stage1` and `stage2` sharing `u=3/7` (`sigma_v=0.9`).
2. **`MiniMax H3 pi-H3 Aligned Loader`** (`MiniMaxH3PiH3AlignedLoader`): Clones base MODEL, replaces 57 non-LoRA tensors, and applies 150 rank-64 LoRAs (`to_out`, half-swapped `fc1`, explicit chunked `fc2`) via `residual_branch` (default, quantization-safe) or `comfy_patch`.
3. **`MiniMax H3 Looped Core Apply`** (`MiniMaxH3LoopedApply`): Loops DiT blocks `[22..38)` `1–4×` (`R=2` recommended for speed/quality, `R=3` official hero), with `core_lora`, `recur_lora`, RAM, Audio RAM, AnchorMix, FP32 RMS, per-head Video-Only Gated XSA, and DynamicVRAM prefetch preservation.
4. **`MiniMax H3 Clean Audio Tail`** (`MiniMaxH3CleanAudioTail`): Re-synthesizes clean 32 kHz stereo audio from Stage 1's **`output`** latent (`carry_step1`, automatic FP32 `4/13` carry unscaling) or fresh noise (`v2a_fresh`) with Modality-Split `int8`/`fp8`/`bf16`/proxy/CPU KV caching and `euler` / `ab2_variable` solvers.
5. **`MiniMax H3 Grain Stabilize`** (`MiniMaxH3GrainStabilize`): Chunked zero-blur temporal high-frequency micro-grain stabilizer (`strength=0.85`).

---

## Credits & License / クレジット・ライセンス

- **Code**: Apache License 2.0 (see [`LICENSE`](LICENSE)). Adapted for ComfyUI from [ModelsLab/MiniMax-H3-Looped](https://github.com/ModelsLab/MiniMax-H3-Looped) (Copyright 2026 ModelsLab & MStudio, Apache 2.0).
- **Upstream ecosystems**: [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [DataifyResearch/Minimax-h3_Singularity_V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3), [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3), [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI).
- **Model Weights**: No weights are distributed in this repository. All model weights remain subject to their upstream licenses (including the MiniMax H3 Community License and its regional restrictions).
