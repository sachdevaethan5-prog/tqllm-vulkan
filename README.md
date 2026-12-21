# tqllm-vulkan

**A 35B model as a fast local coding agent on an 8 GB AMD card, on Windows.**

This is a fork of [tqLLM](https://github.com/turbo-tan/tqllm) by David Y. Tan
([@coffeecup2020](https://x.com/coffeecup2020)), used under the Apache License 2.0. The engine, weight formats,
expert cache, Vulkan backend, Qwen4 engine and DFlash2 drafter are tqLLM's work (see [NOTICE](NOTICE) and
[Credits](#credits)). This fork adds a native Windows build and the speed work that makes Qwen4-35B-A3B fast on a
card that holds only a quarter of it. For NVIDIA, Apple Silicon and the other models, use
[the original project](https://github.com/turbo-tan/tqllm).

## Results

Tested on: AMD Radeon RX 6600 (8 GB, PCIe x8), Ryzen 5 5600X3D (6 cores), 48 GB RAM, Windows 11. Model
Qwen4-35B-A3B UD-IQ4_XS (about 18 GB) with the DFlash2 Q8_0 drafter, 24K context, thinking off, greedy decoding.

| Measure | Start of this fork's speed work | Now | Change |
| --- | ---: | ---: | ---: |
| Writing speed, code | 31 tok/s | 62 to 71 tok/s | about 2.1x |
| Writing speed, prose | not measured | 35 to 39 tok/s | |
| Reading a new prompt | 99 tok/s (2,284 tokens) | 540 tok/s (7.5K and 22K tokens) | about 5.5x |
| Reading a new 22,353-token prompt | 105 s | 41.6 s | 2.5x |
| First token of a follow-up message | about 18 s | 0.2 to 0.7 s | 25x or more |
| Agent turn adding about 750 tokens to a 12K to 16K-token conversation, prompt part | not measured | 2.4 to 2.9 s | |
| GPU time per 8-token verify step | 99 ms | 45 ms | 2.2x |
| OpenCode agent task "configuration precedence" | 44.8 s | 27.9 s | 1.6x |
| OpenCode agent task "atomic ledger update" | 48.0 s | 35.7 s | 1.3x |

The first native Windows build wrote 7 to 11 tok/s and read prompts at about 50 tok/s on this PC. For comparison, a
Qwen4-35B-A3B fine-tune (Q4_K_M) under llama.cpp's Vulkan backend on the same PC wrote 14.9 to 16.8 tok/s.

## What this fork did

The model is about 18 GB; the card has 8 GB. Each of the model's 40 layers has 256 experts and each token uses 8 of
them, so most tokens need experts that are not on the card, and copying them over the PCIe link was the bottleneck.
The changes, and what each buys on this hardware:

| Change | Benefit on an 8 GB AMD card |
| --- | --- |
| **Native Windows build** (clang-cl + MSVC, AVX2 CPU kernels, CI that publishes `tqserve.exe`) | runs without WSL or Docker; AVX2 alone about doubled speed over the first build |
| **Prompt reuse in RAM** (state and attention rows of past prompts kept in 4 GB of system RAM, saved every turn) | follow-ups and agent steps with the same system prompt start in under a second instead of about 18 s |
| **Layer-major prompt reading** (each layer runs up to eight 256-token chunks (2048 tokens) at once; double-buffered expert copies; GPU commands recorded at load) | each expert crosses PCIe once per prompt instead of once per chunk: prompt reading about 2x faster |
| **CPU and GPU split each step** (missed experts past the first two a layer run on the CPU with AVX2 while the card runs the ones it holds) | the idle CPU cores replace slow PCIe copies; a third of the CPU threads by default so the desktop stays smooth |
| **int8 GPU math** (RDNA2 packed int8 dot products for the batch-8 matmuls, faster IQ4_XS and Q4_K expert kernels, attention split across the card) | GPU time per speculative step cut from 99 ms to 45 ms |
| **Prompt reading on int8 math and the copy engine** (int8 prompt matmuls for Q8_0 / Q4_K / Q5_K / Q6_K with split-K for small matrices, int8 expert passes, expert uploads on the card's copy engine read straight from locked RAM while the previous pass computes) | a new 22K-token prompt in 41.6 s instead of 105 s; GPU time per 256-token chunk 808 to 435 ms |
| **Profiling tools** (`TQLLM_DEBUG=profile`, `tqvk-run --profile-verify`, `TQLLM_DEBUG=shader_info` for AMD register and spill data) | shows where each millisecond goes, which is how every change above was chosen |

The full explanation, with every measurement and setting:
**[docs/guides/windows-amd-vulkan.md](docs/guides/windows-amd-vulkan.md)**.

The int8 paths are not bit-identical to float: on a 315-token greedy reference they agreed on 306 to 309 positions,
and every difference was at a near-tie between the top two tokens.

## Run it

1. Download `tqllm-windows-vulkan` from the latest successful
   [windows-vulkan workflow run](https://github.com/sachdevaethan5-prog/tqllm-vulkan/actions/workflows/windows-vulkan.yml) (`tqserve.exe`, `tqvk-run.exe`).
2. Download the model from [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ4_XS`, both parts) and
   the drafter `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` from
   [YTan2000/Qwen4.0-35B-A3B-TQ](https://huggingface.co/YTan2000/Qwen4.0-35B-A3B-TQ) (`drafters/`). Use an SSD if you
   can; the model is read once at load.
3. Start the server:

```powershell
.\tools\windows\Start-tqLLM.ps1 -ServerPath .\tqserve.exe `
  -ModelPath D:\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  -DraftPath D:\models\Qwen4-35B-A3B-DFlash2-Q8_0.gguf `
  -Name qwen4-35b-a3b -Context 24576 -ExpertSlots 58 -WaitForReady
```

4. Point any OpenAI-compatible client (OpenCode, T3 Code, Continue, ...) at `http://127.0.0.1:18081/v1`.

If the display runs on another GPU, pass `-VkDevice N` (the card's index in `vulkaninfo`). System RAM holds the
whole model (about 18 GB, 16.6 GB of it locked for the copy engine) plus up to 4 GB of kept prompts; 48 GB was tested. Settings for small cards (`TQLLM_VK_EXPERT_SLOTS`, `TQLLM_VK_MISS_UPLOADS`, `TQLLM_VK_THREADS`,
`TQLLM_VK_PROMPT_CACHE_MB`) are in the [guide](docs/guides/windows-amd-vulkan.md#run-it) and
[docs/FLAGS.md](docs/FLAGS.md).

## What limits it now

Dense layer math and expert copies over PCIe 4.0 x8 (12.6 GB/s) when reading prompts, and the CPU half of each step
when writing. A card with more memory or a full x16 link helps most. Only Qwen4-35B-A3B on the Vulkan backend was tuned and tested
here; everything else in the tree is upstream tqLLM as forked.

## Credits

tqLLM is created by David Y. Tan and licensed under Apache-2.0. This fork keeps tqLLM's [NOTICE](NOTICE) file and its
credit, as the license requires. If you publish results built on this, please credit tqLLM and tag
[@coffeecup2020](https://x.com/coffeecup2020) on X, as the upstream project asks
([policy](AGENTS.md#credit-when-you-build-on-tqllm)).

tqLLM itself is built on work from Qwen, ggml/llama.cpp, Google Research, z-lab, Tom Turney, spiritbuun, turboderp
([ExLlamaV3](https://github.com/turboderp-org/exllamav3)), [@Scoobylolo](https://github.com/Scoobylolo),
[@Robinlovelace](https://github.com/Robinlovelace), [@fdematos](https://github.com/fdematos) and the contributors
listed in [Credits](docs/CREDITS.md). Third-party notices remain in [NOTICE](NOTICE). Model weights and third-party
components keep their own licences.

Support the original project: [tqLLM](https://github.com/turbo-tan/tqllm) |
[Buy Me a Coffee](https://www.buymeacoffee.com/davidytan2000) | [GoFundMe](https://gofund.me/0f79d4274)
