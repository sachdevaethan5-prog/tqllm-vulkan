# Qwen4-35B-A3B on Windows with an 8 GB AMD card (Vulkan)

This fork of [tqLLM](https://github.com/turbo-tan/tqllm) (David Y. Tan, Apache-2.0) runs Qwen4-35B-A3B on a Windows PC
whose GPU holds only a quarter of the model: an AMD Radeon RX 6600 (8 GB, PCIe x8), a Ryzen 5 5600X3D and 48 GB of RAM.
Everything here builds on tqLLM's Vulkan backend, its Qwen4 engine, its expert cache and its DFlash2 drafter. The
changes below are what it took to make that backend fast on this class of machine.

## What this fork adds

Build and platform

- Windows build with clang-cl + MSVC + Ninja and AVX2 CPU kernels, and a GitHub Actions workflow
  (`.github/workflows/windows-vulkan.yml`) that installs the LunarG Vulkan SDK and publishes `tqserve.exe` and
  `tqvk-run.exe` as an artifact.
- Windows CPU feature detection and worker wakeups for the CPU expert kernels.

Prompt processing

- Layer-major prefill over up to four 256-token chunks a pass, with the 128 and 64 token tails in the same pass and the
  prefill graphs recorded at load.
- Batched attention with one workgroup per KV head and token.
- Prompt prefixes kept in host memory with their attention rows (LRU, `TQLLM_VK_PROMPT_CACHE_MB`, default 4096), saved
  at turn ends, so a follow-up or a new task with the same system prompt starts from the kept state.
- Double-buffered staging for expert uploads, large fills over four threads.

Generation (speculative decoding, 8-token verify)

- Missed experts beyond the first `TQLLM_VK_MISS_UPLOADS` (default 2) a layer run on the CPU (IQ4_XS and Q4_K rows in
  `cpu_kquant`), overlapped with the card's resident experts. The CPU work items cover only the experts that were
  picked.
- Batch-8 dense matmuls on packed int8 dot products (`VK_KHR_shader_integer_dot_product`): activations quantized to
  int8 per 32 columns, one dot4 in place of four FMAs (`matmul8q.comp`); matrices with few rows quantize once and give
  each row 32 or 64 lanes (`q8act.comp`, `matmul8x.comp`). `TQLLM_VK_INT_DOT=0` turns this off.
- Expert matvecs (`mvxg.comp`): IQ4_XS reads four quant bytes a load with its value table in shared memory, Q4_K
  decodes its scales once a sub-block pair.
- Verify-step attention split over 8 workgroups per (KV head, token) and merged.

Diagnostics

- `TQLLM_DEBUG=profile`: per-request reuse, prefill split (layers, uploads, expert passes) and per-round decode split.
- `tqvk-run --profile-verify` / `--profile-prefill`: GPU time per kernel, with the matrix shape of each batched matmul.
- `TQLLM_DEBUG=shader_info[:NAME]` (AMD): registers, LDS and scratch of every pipeline, and the disassembly of NAME.

## Results (RX 6600, Qwen4-35B-A3B UD-IQ4_XS + DFlash2 Q8_0, 24K context, 60 expert slots a layer)

| Measure | Before this fork's speed work | Now |
| --- | ---: | ---: |
| Verify-8 GPU time per round (2.3K context) | 99 ms | 45 ms |
| Generation, code prompt (greedy) | 31 tok/s | 62 to 71 tok/s |
| Generation, prose prompt (greedy) | not measured | 35 to 39 tok/s |
| Cold prompt reading, 2,284 tokens | 99 tok/s | 192 tok/s |
| Follow-up or same-system-prompt request, time to first token | about 18 s | 0.2 to 0.7 s |
| OpenCode agent task, "configuration precedence" | 44.8 s | 27.9 s |

The int8 paths are not bit-identical to the FP32 ones: on a 315-token greedy reference the verify path agreed on
306 to 309 positions, and every disagreement sat at a near-tie (top-2 logit margin 0.02 to 0.47, median margin 7.6).

What limits it now: copying experts over PCIe (about 8 GB/s, 9 GB for a 512-token prompt), the card's FP32 prefill
GEMMs, and the CPU half of each decode layer.

## Run it

1. Download the `tqllm-windows-vulkan` artifact from the latest successful `windows-vulkan` workflow run (or build:
   see the workflow for the exact cmake line).
2. Put the model and the drafter on a fast disk, for example
   `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (+ `-00002`) and `Qwen4-35B-A3B-DFlash2-Q8_0.gguf`.
3. Start the server with `tools/windows/Start-tqLLM.ps1`:

```powershell
.\tools\windows\Start-tqLLM.ps1 -ServerPath .\tqserve.exe `
  -ModelPath D:\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  -DraftPath D:\models\Qwen4-35B-A3B-DFlash2-Q8_0.gguf `
  -Name qwen4-35b-a3b -Context 24576 -ExpertSlots 60 -WaitForReady
```

`-VkDevice` picks the Vulkan device (vulkaninfo order) when the display runs on another card. Point any
OpenAI-compatible client at `http://127.0.0.1:18081/v1`.

Settings that matter on an 8 GB card: `TQLLM_VK_EXPERT_SLOTS` (experts kept on the card per layer; 60 leaves room for
24K context), `TQLLM_VK_MISS_UPLOADS` (missed experts copied per layer per step; the rest run on the CPU),
`TQLLM_VK_THREADS` (CPU expert threads; default a third of the logical CPUs so the desktop stays smooth).
