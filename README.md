# ComfyUI-MiniMaxH3-Looped

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hibalos/ComfyUI-MiniMaxH3-Looped/blob/main/notebooks/colab_t4_l4_looped_h3.ipynb)

**[English](#english) | [日本語](#日本語)**

![Colab T4 Pure Singularity V3 INT8 — Looped OFF vs R=2 vs R=3](assets/colab_t4_3up_preview.jpg)
*Pure official `Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors` running on Google Colab Tesla T4 (`14.56 GiB` VRAM, High-RAM, `672×384`, Seed 42).*

---

<a id="english"></a>
## English

Zero-dependency, low-VRAM ComfyUI custom nodes, ready-to-import workflows, and a Colab notebook for **[ModelsLab/MiniMax-H3-Looped](https://github.com/ModelsLab/MiniMax-H3-Looped) (Looped-H3 v2.1)**.

While the upstream Diffusers pipeline keeps full BF16 weights + BF16 KV cache resident (~133 GiB VRAM at `1344×768×124f`), this ComfyUI port runs cleanly on **16 GB consumer GPUs (`1344×768×124f` verified on RTX 5070 Ti 16 GB via OCuLink x4)** and **Google Colab Tesla T4 (`14.56 GiB` VRAM, High-RAM, verified at `672×384×56f` with pure official Singularity V3 INT8)**.

### Key Features

- **Zero external dependencies**: Uses only stock ComfyUI + PyTorch + `safetensors` + `numpy`. No `ComfyUI-piFlow`, `lakonlab`, `diffusers`, or `flash_attn` required.
- **Minimal 0.55 GiB adapter download**: Reuses your existing MiniMax H3 / Singularity V3 INT8 (or BF16/FP8/GGUF) DiT, Qwen3-VL text encoder, and VAEs — no 79 GiB re-download.
- **Universal GPU & quantization support (T4 SM75 to Blackwell SM120)**:
  - **Modality-Split Per-Head-Channel `int8` KV Cache**: Keeps Text/Reference tokens lossless in compute dtype while compressing only Video KV to 1 byte/element (`torch.int8`, ~41 dB SQNR), working natively on Colab T4 without FP8 hardware.
  - **Residual-Branch LoRA + 4096-row Chunked SwiGLU**: Preserves INT8 ConvRot base weights without re-quantization loss, prevents silent `fc2` forward-hook bypass on `comfy.ops.linear_input_act`, and cuts MLP peak activation buffer from ~1.01 GiB to ~224 MiB.
  - **FP32 Reductions Throughout**: Loop RMS normalizations, AnchorMix, per-head Gated XSA projections, and `carry_step1` Audio Tail scaling all accumulate in FP32 to prevent FP16 overflow on Turing GPUs.
  - **Standalone Clean Audio Tail**: `MiniMaxH3CleanAudioTail` works with **zero adapters** on any MiniMax H3 / Singularity V3 checkpoint (`carry_step1` rewind and `v2a_fresh` video-to-audio modes).

### Install

Requires recent **ComfyUI** with native MiniMax H3 AV support (`comfy/ldm/minimax/model.py` + `LTXVSeparateAVLatent` / `LTXVConcatAVLatent`).

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/hibalos/ComfyUI-MiniMaxH3-Looped.git
```

Restart ComfyUI — no `pip install` needed.

#### Download only the 0.55 GiB adapters

Run once from your `ComfyUI/` root directory (Python standard library only, skips existing files):

```bash
python -c "import pathlib,urllib.request as u; root=pathlib.Path('models/minimax_h3_looped'); files=['looped_adapter/looped_h3_adapter.safetensors','looped_adapter/looped_h3_config.json','pih3_step23_aligned/diffusion_pytorch_model.safetensors']; [(p.parent.mkdir(parents=True,exist_ok=True),u.urlretrieve('https://huggingface.co/ModelsLab/MiniMax-H3-Looped/resolve/ecce188ad9ad3c24bf31d79094a7b782ba6aa8c4/'+f,str(p)+'.part'),pathlib.Path(str(p)+'.part').replace(p)) for f in files if not (p:=root/f).exists()]"
```

Or with `hf`:

```bash
hf download ModelsLab/MiniMax-H3-Looped \
  --revision ecce188ad9ad3c24bf31d79094a7b782ba6aa8c4 \
  --include "looped_adapter/*" "pih3_step23_aligned/*" \
  --local-dir models/minimax_h3_looped
```

Adapters are also auto-discovered under `models/loras/` and `models/diffusion_models/`.

#### Base Models (use your existing checkpoints)

- **Base DiT**: [`Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors`](https://huggingface.co/ModelsLab/MiniMax-H3-Looped) (19.53 GiB, exact upstream Singularity V3 INT8 ConvRot; Audio Tail works on any MiniMax H3 AV checkpoint).
- **Text Encoder**: [`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3) (25.28 GiB, works on all GPUs from T4 to Blackwell; Blackwell GPUs can also use `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` 14.61 GiB).
- **VAEs**: `minimax_h3_video_vae_fp16.safetensors` (4.85 GiB) or `minimax_h3_video_vae_int8_convrot.safetensors` (2.62 GiB) + `minimax_h3_audio_vae_fp32.safetensors` (0.56 GiB).

### Workflows & Colab Notebook

Drop any JSON from [`workflows/`](workflows/) into ComfyUI (batch `1`, `24 fps`, frame count `17k+5` such as `56` or `124`, dimensions divisible by `32`):

| File | Adapters Required | Purpose |
|---|---|---|
| [`workflows/01_audio_tail_only_lowvram.json`](workflows/01_audio_tail_only_lowvram.json) | **None (0 B)** | Generate clean stereo audio for any existing video (`v2a_fresh`). |
| [`workflows/02_hybrid_pih3_audio_tail.json`](workflows/02_hybrid_pih3_audio_tail.json) | `pih3_step23_aligned` (0.47 GiB) | **Fast Hybrid (Looped OFF)**: Stage 1 Base Singularity → Stage 2 pi-H3 → Clean Audio Tail. |
| [`workflows/03_looped_h3_full_lowvram.json`](workflows/03_looped_h3_full_lowvram.json) | Both (0.55 GiB) | **Full Looped-H3 v2.1**: Stage 1 Looped Core (`R=2`/`R=3`) → Stage 2 pi-H3 → Clean Audio Tail → Grain Stabilize. |
| [`notebooks/colab_t4_l4_looped_h3.ipynb`](notebooks/colab_t4_l4_looped_h3.ipynb) | Auto-downloaded | Ready-to-run Google Colab T4 High-RAM / L4 notebook. |

### Verification & Real Hardware Benchmarks

#### 1. Gate 0 — Numerical Parity vs Upstream Algorithm (CPU FP32, 16/16 PASS)

Run `python -B custom_nodes/ComfyUI-MiniMaxH3-Looped/tests/test_cpu_parity.py`:

| Check | Measured Result |
|---|---|
| Zero-adapter identity (`R=1`) | Relative L2 `2.36e-8` (max abs `2.38e-7`) |
| Full Looped Core (`R=3`, Core+Recur LoRA, RAM, Audio RAM, AnchorMix, XSA, SwiGLU) | Relative L2 **`1.24e-7`** vs reference `adapter.py` |
| `pi-H3` Aligned (`residual_branch`, 57 replacements + 150 rank-64 LoRAs incl. `fc1` swap & explicit `fc2`) | Relative L2 **`5.54e-8`** |
| Clean Audio Tail (4-step `carry_step1` `4/13` unscaling + frozen VT KV) | Max Relative L2 **`1.06e-7`** vs reference `pipeline.py` |
| Modality-Split Per-Head-Channel `int8` KV (8,192 tokens) | **`40.92 dB` SQNR** (Text/Ref lossless) |
| Variable-step AB2 solver | Observed convergence order **`1.958`** |
| Simulated FP16 (Colab T4) | **0 NaN / 0 Inf** |
| Official safetensors header compatibility | **422 + 357 tensors**, 0 errors |

#### 2. Real GPU Verification (Single-Seed Case Study: Seed 42, Same Prompt & `GrainStabilize=0.85`)

- **RTX 5070 Ti 16 GB (OCuLink Gen4 x4, `1344×768`, `124 frames` / 5.17s, Singularity V3 INT8 community merge, NVML peak VRAM)**:
  - `Looped OFF (Base → pi-H3 + Tail)`: Phase 1 `127.85s`, Tail (`proxy_gpu_int8 384p`, 12-step Euler) `48.14s` *(first cold run)* / `~36.2s` *(warm)*, Peak `15,319 MiB`.
  - `Looped ON R=2`: Phase 1 **`133.11s` (+4.1% vs OFF)**, Tail `36.32s`, Peak `15,311 MiB`.
  - `Looped ON R=3`: Phase 1 `150.54s` (+17.7% vs OFF), Tail `36.19s`, Peak `15,301 MiB`.
  - Audio Tail reduced 20–300 Hz low-band rumble by **~28.5 dB** (`-32.6 → -61.2 dBFS`), dropped p10 silence floor (`-33.5 → -55.1 dBFS`), and improved active-vs-quiet 300 Hz–12 kHz contrast by **+8.0 dB** (`r = 0.89`), while also lowering overall loudness (~10–14 dB).
- **Google Colab Tesla T4 (`14.56 GiB` VRAM, SM75, High-RAM 50 GiB, `672×384`, `56 frames` generated, pure official `Singularity V3` INT8, PyTorch peak allocated VRAM)**:
  - `Looped OFF (Base → pi-H3 + Tail)`: Phase 1 `96.81s`, Tail (`gpu_int8`, 12-step Euler) `49.05s`, Peak `12,831 MiB` alloc.
  - `Looped ON R=2`: Phase 1 **`101.41s` (+4.8% vs OFF)**, Tail `49.50s`, Peak `13,240 MiB` alloc.
  - `Looped ON R=3`: Phase 1 `115.44s` (+19.2% vs OFF), Tail `49.35s`, Peak `13,333 MiB` alloc.
  - Completed with **0 OOM and 0 NaN/Inf**.

> **Practical Notes**:
> - In our single-seed case study (`Seed 42`), **`R=2`** captured nearly all framing/structure improvements over `Looped OFF` for only **+4–5% Phase 1 runtime** (`R=3` showed diminishing visual returns for +18–19% runtime).
> - Clean Audio Tail **re-synthesizes** audio from Step 1 latents rather than filtering post-hoc; overall loudness is quieter, so apply linear gain matching when comparing against non-Tail clips.
> - Single-seed, single-prompt tests verify functional porting and low-VRAM feasibility rather than universal statistical superiority.

### Hardware & Low-VRAM Matrix

| Hardware | Recommended `kv_mode` | `proxy_short_edge` | `mlp_chunk_tokens` | Notes |
|---|---|---:|---:|---|
| **Colab T4** (14.56 GiB VRAM, **High-RAM 50 GiB**) | `gpu_int8` (≤384p) / `proxy_gpu_int8` | `256–384` | `4096` | Verified end-to-end (`672×384×56f`). Standard 12.7 GiB RAM T4 cannot hold 25 GiB TE + 19.5 GiB DiT; use High-RAM or L4. |
| **Colab L4 / RTX 24 GB** | `auto` / `proxy_gpu_int8` | `384–480` | `4096` | Comfortable headroom for `960×544` / `1344×768` proxy INT8 KV. |
| **RTX 12–16 GB (incl. OCuLink x4 eGPU)** | `proxy_gpu_int8` (`auto`) | `384` (`480` for speech) | `4096` | Verified at `1344×768×124f`. Avoid `cpu_*` over x4 links. |
| **RTX 32–48 GB** | `gpu_int8` / `gpu_fp8` | `0` (full-res) | `4096` | Full-res Modality-Split 1-byte KV (~25.4 GiB at 768p 124f). |
| **80–96 GB (RTX PRO 6000 / H100 / B200)** | `gpu_bf16` + `precision_mode=w8a16` | `0` (full-res) | `4096` | Lossless full-res BF16 KV (~50.4 GiB) + INT8-resident W8A16 DiT (~70.6 GiB total). |

### Nodes Overview

1. **`MiniMax H3 Looped 4-Step Sigmas`** (`MiniMaxH3LoopedSigmas`): Outputs exact `U_PIH3_4STEP = [1, 5/7, 3/7, 1/7, 0]` (`shift=12.0`) split into `stage1` and `stage2` sharing `u=3/7` (`sigma_v=0.9`).
2. **`MiniMax H3 pi-H3 Aligned Loader`** (`MiniMaxH3PiH3AlignedLoader`): Clones base MODEL, replaces 57 non-LoRA tensors, and applies 150 rank-64 LoRAs (`to_out`, half-swapped `fc1`, explicit chunked `fc2`) via `residual_branch` (default, quantization-safe) or `comfy_patch`.
3. **`MiniMax H3 Looped Core Apply`** (`MiniMaxH3LoopedApply`): Loops DiT blocks `[22..38)` `1–4×` (`R=2` recommended for speed/quality, `R=3` official hero), with `core_lora`, `recur_lora`, RAM, Audio RAM, AnchorMix, FP32 RMS, per-head Video-Only Gated XSA, and DynamicVRAM prefetch preservation.
4. **`MiniMax H3 Clean Audio Tail`** (`MiniMaxH3CleanAudioTail`): Re-synthesizes clean 32 kHz stereo audio from Stage 1's **`output`** latent (`carry_step1`, automatic FP32 `4/13` carry unscaling) or fresh noise (`v2a_fresh`) with Modality-Split `int8`/`fp8`/`bf16`/proxy/CPU KV caching and `euler` / `ab2_variable` solvers.
5. **`MiniMax H3 Grain Stabilize`** (`MiniMaxH3GrainStabilize`): Chunked zero-blur temporal high-frequency micro-grain stabilizer (`strength=0.85`).

---

<a id="日本語"></a>
## 日本語

**[ModelsLab/MiniMax-H3-Looped](https://github.com/ModelsLab/MiniMax-H3-Looped)（Looped-H3 v2.1）** を ComfyUI で動かすための、**外部依存ゼロ・低 VRAM 対応カスタムノード、即導入ワークフロー、Colab ノートブック**です。

公式 Diffusers パイプラインは BF16 全常駐＋BF16 KV キャッシュで約 133 GiB（`1344×768・124f`）を要しますが、本パックは **16GB コンシューマ GPU（RTX 5070 Ti 16GB / OCuLink x4 で `1344×768・124f` 完走）** および **Google Colab Tesla T4（14.56 GiB VRAM / High-RAM で純公式 Singularity V3 INT8 による `672×384・56f` 完走）** を実機確認しています。

### 主な特徴

- **外部依存ゼロ**: 標準の ComfyUI・PyTorch・`safetensors`・`numpy` のみで動作。`ComfyUI-piFlow` / `lakonlab` / `diffusers` / `flash_attn` は不要です。
- **最小差分 0.55 GiB のみ**: 既存の MiniMax H3 / Singularity V3 INT8（または BF16/FP8/GGUF）DiT・Qwen3-VL・VAE をそのまま流用でき、79 GiB 一式の再ダウンロードは不要です。
- **幅広い GPU・量子化形式に対応（T4 SM75 〜 Blackwell SM120）**:
  - **モダリティ分離 Per-Head-Channel `int8` KV キャッシュ**: Text / 参照トークンは無圧縮保護し、映像 KV のみを 1 byte/要素（`torch.int8`, SQNR 約 41 dB）へ圧縮。FP8 非対応の Colab T4 でもネイティブに動作します。
  - **残差枝 LoRA ＋ 4096行固定チャンク SwiGLU**: INT8 ConvRot 重みを再量子化せずにそのまま活かし、`comfy.ops.linear_input_act` による `fc2` hook 不発を回避しつつ MLP 活性バッファを約 1.01 GiB → 約 224 MiB へ削減します。
  - **全面 FP32 集計**: ループ内 RMS 正規化・AnchorMix・ヘッド別 Gated XSA 内積・`carry_step1` 変換をすべて FP32 集計し、Turing（Colab T4）の FP16 オーバーフロー（NaN）を防ぎます。
  - **Clean Audio Tail 単体利用可能**: `MiniMaxH3CleanAudioTail` は **アダプタ 0 バイト** で既存の任意の MiniMax H3 / Singularity V3 チェックポイントへ後掛けできます（`carry_step1` / `v2a_fresh` 両対応）。

### 導入手順

MiniMax H3 AV ネイティブ対応（`comfy/ldm/minimax/model.py` ＆ `LTXVSeparateAVLatent` / `LTXVConcatAVLatent`）を含む ComfyUI を用意し、以下を実行して再起動してください（追加 `pip install` 不要）。

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/hibalos/ComfyUI-MiniMaxH3-Looped.git
```

#### 最小差分（0.55 GiB）のダウンロード

`ComfyUI/` ルートで一度だけ実行してください（Python 標準ライブラリのみ、既存ファイルはスキップ）：

```bash
python -c "import pathlib,urllib.request as u; root=pathlib.Path('models/minimax_h3_looped'); files=['looped_adapter/looped_h3_adapter.safetensors','looped_adapter/looped_h3_config.json','pih3_step23_aligned/diffusion_pytorch_model.safetensors']; [(p.parent.mkdir(parents=True,exist_ok=True),u.urlretrieve('https://huggingface.co/ModelsLab/MiniMax-H3-Looped/resolve/ecce188ad9ad3c24bf31d79094a7b782ba6aa8c4/'+f,str(p)+'.part'),pathlib.Path(str(p)+'.part').replace(p)) for f in files if not (p:=root/f).exists()]"
```

`hf` CLI の場合：

```bash
hf download ModelsLab/MiniMax-H3-Looped \
  --revision ecce188ad9ad3c24bf31d79094a7b782ba6aa8c4 \
  --include "looped_adapter/*" "pih3_step23_aligned/*" \
  --local-dir models/minimax_h3_looped
```

`models/loras/` や `models/diffusion_models/` に置いた場合も自動検出されます。

#### ベースモデル（手元のモデルを流用可能）

- **ベース DiT**: [`Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors`](https://huggingface.co/ModelsLab/MiniMax-H3-Looped)（19.53 GiB、公式 Singularity V3 INT8 ConvRot。Audio Tail 単体は他の MiniMax H3 AV モデルでも動作）
- **テキストエンコーダ**: [`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3)（25.28 GiB、T4〜Blackwell 全 GPU 共通。Blackwell 世代は `nvfp4_awq` 14.61 GiB も利用可）
- **VAE**: `minimax_h3_video_vae_fp16.safetensors`（4.85 GiB）または `minimax_h3_video_vae_int8_convrot.safetensors`（2.62 GiB）＋ `minimax_h3_audio_vae_fp32.safetensors`（0.56 GiB）

### 同梱ワークフロー＆Colab ノートブック

[`workflows/`](workflows/) の JSON を ComfyUI へドロップして使用します（推奨：バッチ `1`、24 fps、フレーム数 `17k+5` [`56`/`124`等]、幅・高さ 32 の倍数）：

| ファイル | 必要な差分 | 内容 |
|---|---|---|
| [`workflows/01_audio_tail_only_lowvram.json`](workflows/01_audio_tail_only_lowvram.json) | **不要（0 B）** | 既存動画にクリーンなステレオ音声を新規生成（`v2a_fresh`）。 |
| [`workflows/02_hybrid_pih3_audio_tail.json`](workflows/02_hybrid_pih3_audio_tail.json) | `pih3_step23_aligned` (0.47 GiB) | **高速 Hybrid（Looped なし）**：前半 Base Singularity → 後半 pi-H3 → Clean Audio Tail。 |
| [`workflows/03_looped_h3_full_lowvram.json`](workflows/03_looped_h3_full_lowvram.json) | 両方 (0.55 GiB) | **Looped-H3 v2.1 フル構成**：前半 Looped（`R=2`/`R=3`）→ 後半 pi-H3 → Audio Tail → Grain Stabilize。 |
| [`notebooks/colab_t4_l4_looped_h3.ipynb`](notebooks/colab_t4_l4_looped_h3.ipynb) | 自動取得 | Google Colab（T4 High-RAM / L4）でそのまま動かせるノートブック。 |

### 移植検証と実機ベンチマーク

#### 1. Gate 0 — 公式アルゴリズムとの CPU FP32 数値一致（16/16 PASS）

`python -B custom_nodes/ComfyUI-MiniMaxH3-Looped/tests/test_cpu_parity.py` で検証：

| テスト項目 | 実測結果 |
|---|---|
| ゼロアダプタ恒等性（`R=1`） | 相対 L2 `2.36e-8`（最大絶対誤差 `2.38e-7`） |
| Looped Core フル実行（`R=3`、全 LoRA / RAM / Audio RAM / AnchorMix / XSA / SwiGLU） | 相対 L2 **`1.24e-7`**（公式 `adapter.py` 参照比） |
| `pi-H3` Aligned（`residual_branch`、57置換＋150組 rank-64 LoRA、`fc1`入替・明示`fc2`） | 相対 L2 **`5.54e-8`** |
| Clean Audio Tail（4-step、`carry_step1` `4/13` 復元＋凍結 VT KV） | 最大相対 L2 **`1.06e-7`**（公式 `pipeline.py` 参照比） |
| モダリティ分離 Per-Head-Channel `int8` KV（8,192 トークン） | **`40.92 dB` SQNR**（Text/Ref 無劣化） |
| 可変刻み AB2 ソルバー | 観測収束次数 **`1.958`** |
| FP16 模擬（Colab T4 想定） | **NaN / Inf 0件** |
| 公式 safetensors ヘッダー互換性 | **422＋357 テンソル**、未処理・形状不一致 0件 |

#### 2. 実機 GPU 検証（単一シード事例：Seed 42・同一プロンプト・`GrainStabilize=0.85`）

- **ローカル 16GB GPU（RTX 5070 Ti 16GB / OCuLink Gen4 x4、`1344×768・124f` / 5.17秒、Singularity V3 INT8 コミュニティマージ、NVML Peak VRAM）**:
  - `Looped OFF (Base → pi-H3 + Tail)`: Phase 1 `127.85秒`、Tail（`proxy_gpu_int8 384p` 12-step Euler）初回 `48.14秒` / 定常 `~36.2秒`、Peak `15,319 MiB`
  - `Looped ON R=2`: Phase 1 **`133.11秒`（OFF 比 +4.1%）**、Tail `36.32秒`、Peak `15,311 MiB`
  - `Looped ON R=3`: Phase 1 `150.54秒`（OFF 比 +17.7%）、Tail `36.19秒`、Peak `15,301 MiB`
  - Audio Tail により 20–300Hz 低域ノイズを **約 -28.5 dB**（`-32.6 → -61.2 dBFS`）、無音フロア p10 を `-33.5 → -55.1 dBFS` 低減し、300Hz–12kHz の有音／静音コントラストを **+8.0 dB**（相関 `0.89`）改善。一方で全体の絶対音量も約 10〜14 dB 控えめになります。
- **Google Colab Tesla T4（`14.56 GiB` VRAM / SM75 / High-RAM 50 GiB、`672×384・56f` 生成、純公式 `Singularity V3` INT8、PyTorch Peak Alloc VRAM）**:
  - `Looped OFF (Base → pi-H3 + Tail)`: Phase 1 `96.81秒`、Tail（`gpu_int8` 12-step Euler）`49.05秒`、Peak `12,831 MiB`
  - `Looped ON R=2`: Phase 1 **`101.41秒`（OFF 比 +4.8%）**、Tail `49.50秒`、Peak `13,240 MiB`
  - `Looped ON R=3`: Phase 1 `115.44秒`（OFF 比 +19.2%）、Tail `49.35秒`、Peak `13,333 MiB`
  - **OOM 0件・NaN/Inf 0件**で完走。

> **実測に基づく注意点**:
> - 本事例（Seed 42）では **`R=2`** が僅か **+4〜5% の追加時間** で構図・背景ノイズ改善の大半を獲得し、`R=3`（+18〜19%）は視覚差が小さめでした。
> - Clean Audio Tail は後掛けノイズ除去フィルタではなく **Step 1 音声潜在からの再生成** です。全体音圧も落ち着くため、非適用クリップと聴き比べる際は線形ゲインでのラウドネス整合を推奨します。
> - 単一 Seed・単一プロンプトでの結果であり、移植の正当性と低 VRAM 実動作の実証例としてご覧ください。

### 環境別・推奨設定マトリクス

| 環境 | 推奨 `kv_mode` | `proxy_short_edge` | `mlp_chunk_tokens` | 備考 |
|---|---|---:|---:|---|
| **Colab T4**（14.56 GiB VRAM / **High-RAM 50 GiB**） | `gpu_int8`（≤384p） / `proxy_gpu_int8` | `256–384` | `4096` | `672×384×56f` 実機確認済。標準 12.7 GiB RAM 版 T4 は 25 GiB TE＋19.5 GiB DiT が収まらないため High-RAM または L4 推奨。 |
| **Colab L4 / RTX 24 GB** | `auto` / `proxy_gpu_int8` | `384–480` | `4096` | `960×544` や `1344×768` のプロキシ INT8 KV に余裕あり。 |
| **RTX 12–16 GB（OCuLink x4 eGPU 含む）** | `proxy_gpu_int8`（`auto`） | `384`（台詞重視は `480`） | `4096` | `1344×768×124f` 実機確認済。x4 接続では `cpu_*` 転送が重いため GPU プロキシ推奨。 |
| **RTX 32–48 GB** | `gpu_int8` / `gpu_fp8` | `0`（原寸） | `4096` | 原寸モダリティ分離 1バイト KV（768p 124f で約 25.4 GiB）。 |
| **80–96 GB（RTX PRO 6000 / H100 / B200）** | `gpu_bf16` ＋ `precision_mode=w8a16` | `0`（原寸） | `4096` | 原寸無劣化 BF16 KV（約 50.4 GiB）＋ INT8 常駐 W8A16 DiT（計約 70.6 GiB）。 |

### 全 5 ノード概要

1. **`MiniMax H3 Looped 4-Step Sigmas`**（`MiniMaxH3LoopedSigmas`）：公式 `U_PIH3_4STEP = [1, 5/7, 3/7, 1/7, 0]`（`shift=12.0`）を前半・後半（境界 `u=3/7`, `sigma_v=0.9`）に厳密分割して出力。
2. **`MiniMax H3 pi-H3 Aligned Loader`**（`MiniMaxH3PiH3AlignedLoader`）：ベース MODEL を複製し、非 LoRA 57テンソル置換＋rank-64 LoRA 150組（`to_out`・前後半入替 `fc1`・明示チャンク `fc2`）を `residual_branch`（既定・量子化安全）または `comfy_patch` で適用。
3. **`MiniMax H3 Looped Core Apply`**（`MiniMaxH3LoopedApply`）：DiT ブロック `[22..38)` を `1〜4周`（速度・品質バランスは `R=2`、公式規定は `R=3`）反復。`core_lora`/`recur_lora`・RAM・Audio RAM・AnchorMix・FP32 RMS・ヘッド別 Video-Only Gated XSA・DynamicVRAM 先読み維持に対応。
4. **`MiniMax H3 Clean Audio Tail`**（`MiniMaxH3CleanAudioTail`）：Stage 1 の **`output`** 潜在（`carry_step1`、FP32 `4/13` 自動復元）または純ノイズ（`v2a_fresh`）からクリーンな 32 kHz ステレオ音声を再生成。モダリティ分離 `int8`/`fp8`/`bf16`/プロキシ/CPU KV と `euler`/`ab2_variable` に対応。
5. **`MiniMax H3 Grain Stabilize`**（`MiniMaxH3GrainStabilize`）：チャンク処理のゼロブラー時間高周波マイクログレイン安定化（`strength=0.85`）。

---

## Credits & License / クレジット・ライセンス

- **Code / コード**: Apache License 2.0 ([`LICENSE`](LICENSE)). Adapted for ComfyUI from [ModelsLab/MiniMax-H3-Looped](https://github.com/ModelsLab/MiniMax-H3-Looped) (Copyright 2026 ModelsLab & MStudio, Apache 2.0).
- **Upstream / 上流プロジェクト**: [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [DataifyResearch/Minimax-h3_Singularity_V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3), [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3), [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI).
- **Model Weights / モデル重み**: No weights are distributed in this repository. Model weights remain subject to their respective upstream licenses (including the MiniMax H3 Community License and its regional terms). / 本リポジトリにモデル重みは含まれません。各重みは上流ライセンス（MiniMax H3 Community License および地域制限条項を含む）に従います。
