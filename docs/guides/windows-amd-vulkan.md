# Qwen4-35B-A3B on Windows with an 8 GB AMD card (Vulkan)

This fork of [tqLLM](https://github.com/turbo-tan/tqllm) (David Y. Tan, Apache-2.0) runs Qwen4-35B-A3B, a 35 billion
parameter mixture-of-experts model, as a fast local coding agent on an ordinary gaming PC. Everything here builds on
tqLLM's Vulkan backend, its Qwen4 engine, its expert cache and its DFlash2 drafter. This page explains what the fork
changed, why, and what each change buys on this class of hardware.

## The machine and the problem

| Part | What it is | Why it matters |
| --- | --- | --- |
| GPU | AMD Radeon RX 6600, 8 GB, RDNA2 | holds about a quarter of the model; no CUDA, so Vulkan only |
| GPU link | PCIe 4.0 x8, 12.6 GB/s measured for copies | every expert not on the card has to cross this link |
| CPU | AMD Ryzen 5 5600X3D, 6 cores / 12 threads, AVX2 | can compute experts itself, but also runs the desktop |
| RAM | 48 GB | holds the whole 18 GB model, so experts come from RAM, not disk |
| OS | Windows 11 | upstream tqLLM had no native Windows build for this engine |

The model file (UD-IQ4_XS) is about 18 GB. Each of its 40 layers has 256 experts and each token uses 8 of them. On an
8 GB card only about 58 to 60 experts a layer fit next to the rest of the model and a 24K-token context, so most tokens need
experts that are not on the card. Copying them over the PCIe link is what made the first Windows build slow: about
7 to 11 tokens a second when writing and about 50 tokens a second when reading a prompt.

## What the fork changed, and the benefit on this hardware

### 1. A native Windows build

- Builds with clang-cl + MSVC + Ninja, with AVX2 CPU kernels, and a GitHub Actions workflow
  (`.github/workflows/windows-vulkan.yml`) that installs the LunarG Vulkan SDK and publishes `tqserve.exe` and
  `tqvk-run.exe`.
- Windows CPU feature detection, and CPU workers woken directly when work arrives instead of on a timer.

Benefit: runs natively on Windows with no WSL or Docker. AVX2 alone roughly doubled speed over the first build
(writing 10.8 to 21.2 tok/s, prompt reading 50.6 to 95.1 tok/s on a 1.7K-token prompt).

### 2. Never read the same prompt twice

- The state after a prompt is kept in system RAM (4 GB by default, `TQLLM_VK_PROMPT_CACHE_MB`), together with its
  attention rows, and saved at the end of every turn. A follow-up message, an edited last reply, or a new agent task
  with the same system prompt resumes from the kept state.

Benefit: uses the 48 GB of RAM to skip the slow part. Time to the first token of a follow-up dropped from about 18 s
to 0.2 to 0.7 s. Coding agents resend the whole conversation every step, so this is the biggest single win for
agent use.

### 3. Faster prompt reading on a small card

- The prompt is processed one layer at a time over up to eight 256-token chunks (2048 tokens), so each layer's experts are copied to
  the card once for the whole prompt instead of once per chunk. The short leftover chunks (128, 64 and 16 tokens) join
  the same pass, and the GPU command lists are recorded once at load. Before the 16-token chunks joined, the last up
  to 63 tokens of every agent turn ran as separate passes that copied their missed experts again, layer by layer.
- Attention over a batch runs one workgroup per KV head and token.
- Expert copies run on the card's copy engine while it computes (section 7).

Benefit: fewer trips over the PCIe link. Cold prompt reading went from 99 to about 190 tokens a second on a
2,284-token prompt.

### 4. Splitting each step between the card and the CPU

- When writing, missed experts beyond the first two a layer (`TQLLM_VK_MISS_UPLOADS`) are computed on the CPU
  (IQ4_XS and Q4_K rows with AVX2) while the card computes the experts it already holds. The two halves run at the
  same time and meet at the expert sum.
- The CPU work covers only the experts that were actually picked.
- The CPU side uses a third of the logical CPUs by default (`TQLLM_VK_THREADS`) and its workers sleep between layers,
  so the desktop stays smooth.

Benefit: the slow PCIe link and the idle CPU cores now share the work. Copying a missed expert takes longer than
computing it on the 5600X3D, so most misses never cross the link.

### 5. Using the RX 6600's int8 hardware

RDNA2 can multiply four 8-bit numbers in one instruction (`VK_KHR_shader_integer_dot_product`). Speculative decoding
checks 8 drafted tokens per step, so most of the work is small batch-8 matrix products.

- Batch-8 dense matmuls quantize the 8 activation rows to int8 (one scale per 32 values) and use packed int8 dot
  products instead of four separate float multiplies (`matmul8q.comp`).
- Matrices with few rows quantize the activations once and give each output row 32 or 64 lanes (`q8act.comp`,
  `matmul8x.comp`), so the card's 28 compute units stay busy.
- Expert matvecs (`mvxg.comp`): IQ4_XS reads four weight bytes per load with its lookup table in shared memory, and
  Q4_K decodes its scales once per pair of sub-blocks.
- Attention in the verify step is split over 8 workgroups per (KV head, token) and merged, so long contexts use the
  whole card.

`TQLLM_VK_INT_DOT=0` turns the int8 paths off. Benefit: GPU time per 8-token verify step fell from 99 ms to 45 ms.

### 6. Tools to find the next bottleneck

- `TQLLM_DEBUG=profile`: per request, how much of the prompt was reused, the prompt-reading split (layers, expert
  copies, expert passes) and the per-step decode split (GPU, CPU experts, copies).
- `tqvk-run --profile-verify` / `--profile-prefill`: GPU time per kernel, with the matrix shape of each batched
  matmul.
- `TQLLM_DEBUG=shader_info[:NAME]` (AMD): registers, shared memory and spills of every shader, and the disassembly of
  NAME.

### 7. Prompt reading on int8 math and the copy engine

Reading a long prompt is mostly big matrix products and expert copies. Both now use hardware the first builds left idle.

- Prompt matmuls (`gemmq.comp`) quantize each 256-token chunk's activations to int8 once and use packed int8 dot
  products for Q8_0, Q4_K, Q5_K and Q6_K weights, in 128-row x 64-token tiles. Matrices with too few tiles to fill
  the 28 compute units (the 8192 x 260 hyper-connection projection gave 12) split their columns into up to 8 slices
  that are added afterwards (`ksum.comp`).
- Expert passes (`mvxgq.comp`) do the same for the routed experts (IQ4_XS and Q4_K). Each layer's input is quantized
  once, and SwiGLU plus the quantization of its output run only on the rows the pass computes (`silu_q8g.comp`),
  instead of on all 16K rows of a 2048-token batch every pass.
- Expert uploads run on the card's separate copy engine (a transfer-only Vulkan queue): while one pass computes, the
  experts of the next pass are copied into slots the running pass does not read, and a timeline semaphore makes each
  pass wait only for its own copies.
- The copy engine reads the experts straight out of RAM. The 16.6 GB of routed experts are copied once at load into
  locked memory the card can read (`VK_EXT_external_memory_host`; AMD's driver takes private memory but not the
  model file's mapped view), and the file's cached pages for them are dropped, so RAM use stays the same. Before
  this, the CPU copied every expert into a staging buffer first: 124 GB of extra memory traffic on a 22K-token prompt,
  competing with the copy engine for the same RAM.

`TQLLM_DEBUG=sync_uploads` turns the copy engine off and `TQLLM_DEBUG=staged_uploads` keeps the staging copy, to
compare. Benefit: GPU time per 256-token chunk fell from 808 to 435 ms, and a new 22,353-token prompt is read in
41.6 s instead of 105 s (537 tok/s). Greedy choices on a 200-token float reference differ at 4 to 7 positions, all
near-ties.

## Results

Same PC (RX 6600 8 GB, Ryzen 5 5600X3D, 48 GB RAM), Qwen4-35B-A3B UD-IQ4_XS with the DFlash2 Q8_0 drafter, 24K context,
58 expert slots a layer, thinking off, greedy decoding.

| Measure | Start of the speed work | Now | Change |
| --- | ---: | ---: | ---: |
| Writing speed, code | 31 tok/s | 62 to 71 tok/s | about 2.1x |
| Writing speed, prose | not measured | 35 to 39 tok/s | |
| GPU time per 8-token verify step (2.3K context) | 99 ms | 45 ms | 2.2x |
| Reading a new prompt | 99 tok/s (2,284 tokens) | 540 tok/s (7.5K and 22K tokens) | about 5.5x |
| Reading a new 22,353-token prompt | 105 s (December 20 build) | 41.6 s | 2.5x |
| First token of a follow-up or same-system-prompt request | about 18 s | 0.2 to 0.7 s | 25x or more |
| Agent turn adding about 750 tokens (reply + tool output) to a 12K to 16K-token conversation, prompt part | not measured | 2.4 to 2.9 s | |
| OpenCode agent task "configuration precedence" | 44.8 s | 27.9 s | 1.6x |
| OpenCode agent task "atomic ledger update" | 48.0 s | 35.7 s | 1.3x |

The agent turn row comes from `tools/windows/Measure-AgentTurns.ps1`, run against a server started with
`TQLLM_DEBUG=profile` so the log shows each request's prompt time.

For reference, a Qwen4-35B-A3B fine-tune (Q4_K_M) under llama.cpp's Vulkan backend on this PC (experts split between the
card and the CPU) wrote 14.9 to 16.8 tok/s and read prompts at 46.6 to 62.4 tok/s.

Prose is slower than code because the drafter guesses fewer of its tokens right, so each verify step keeps fewer
tokens.

The int8 paths are not bit-identical to the float ones: on a 315-token greedy reference the verify path agreed on
306 to 309 positions, and every disagreement sat at a near-tie (top-2 logit margin 0.02 to 0.47, against a median of
7.6).

What limits it now: on a 22K-token prompt, 25 s of dense layer math (attention and the big matmuls, now int8) and
12.6 s of expert passes, which move about 124 GB over the PCIe 4.0 x8 link while they compute. When writing, the
CPU half of each step and the expert copies. A card with more memory or a full x16 link would cut the copies; a
faster disk only helps the first load.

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
  -Name qwen4-35b-a3b -Context 24576 -ExpertSlots 58 -WaitForReady
```

`-VkDevice` picks the Vulkan device (vulkaninfo order) when the display runs on another card. Point any
OpenAI-compatible client (OpenCode, T3 Code, Continue, ...) at `http://127.0.0.1:18081/v1`.

Settings that matter on an 8 GB card:

- `TQLLM_VK_EXPERT_SLOTS`: experts kept on the card per layer. 58 leaves room for a 24K context, the drafter and the 2048-token prompt passes on 8 GB (Windows lets a process use about 7.3 of the 8 GB).
- `TQLLM_VK_MISS_UPLOADS`: missed experts copied to the card per layer per step (default 2); the rest run on the CPU.
- `TQLLM_VK_THREADS`: CPU expert threads. Default is a third of the logical CPUs so the desktop stays smooth.
- `TQLLM_VK_PROMPT_CACHE_MB`: RAM kept for reusable prompts (default 4096).

RAM: the model's 18 GB are held in memory, 16.6 GB of it locked for the copy engine, plus up to 4 GB of kept prompts.
48 GB was tested.

## Credit

tqLLM, its engine, formats, expert cache and decoding methods are the work of David Y. Tan and the tqLLM contributors.
See [NOTICE](../../NOTICE). If you publish results built on this, please credit tqLLM and tag
[@coffeecup2020](https://x.com/coffeecup2020) on X, as the upstream project asks.
