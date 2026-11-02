# Qwen3-1.7B on TileFoundry — tilelang kernels

Verified on an H200 at **v0.0.1**, 2026-08-04, and on a MetaX C500 on
2026-09-15. Not verified since; nothing in CI re-runs it.

Greedy decoding of the published Qwen3-1.7B checkpoint taken end to end on
TileFoundry: every kernel on the path written here in tilelang, and the whole
decode step replayed from one captured CUDA graph.

    612.5 tok/s   one H200,      batch 1, bf16, greedy, 2048 new tokens
    174.4 tok/s   one MetaX C500, batch 1, bf16, greedy, 2048 new tokens

---

## 1. Environment

Nothing here is installed by this directory; it is what the directory was written
and measured against.

| | H200 | MetaX C500 |
|---|---|---|
| GPU | one NVIDIA H200, driver 575.57.08 | one MetaX C500, MACA 3.7.0.38, driver 3.8.23, `mx-smi` 2.3.1 |
| toolchain | CUDA 12.8 (`nvcc`), `CUDA_HOME` must be set | MACA 3.7 (`mxcc` 1.0.0, `offload-arch=xcore1000`) |
| Python | 3.12 | 3.12.11 |
| `tilefoundry` | installed from the wheel, **not** editable — nothing here reads the source tree | same |
| borrowed from the environment | `torch` 2.9.1+cu128, `transformers`, `tokenizers` | `torch` 2.8.0+metax3.7.2.0, `transformers` 5.14.1 |
| extra package | `tilelang` 0.1.12 | `tilelang` 0.1.9+maca |
| weights | the published `Qwen/Qwen3-1.7B` checkpoint, 3.8 GB on disk | same |

The C500 is not a CUDA device that happens to be slow: `mc-smi` reports compute
capability 8.0 and torch presents it through the CUDA-shaped API, but the
in-tree CUDA backend is unreachable, because `mxcc`/`cucc` reject the PTX inline
asm the CUTLASS-backed kernels are written in. This example is the route that
does not need it.

The tiles are read off the accelerator rather than named, in `fast/profiles.py`:
a GEMV block stages `stages × (BK, BN)` bf16 weights, and the C500 holds a CTA
to **64 KiB** of dynamic shared memory with no opt-in, where the H200 tiles ask
for 98688 B and the launch is refused outright rather than slowed. The narrow
profile (`qkv (128, 32, 8, 128)`, split 64, two stages) is what fits; `run.py`
prints which one it took.

## 2. How this was produced

One agent, one prompt, no human help after it started: Claude Opus 5 at xhigh
reasoning effort, 2.1 hours, 177 tool calls, no sub-agents.

The prompt was thirteen lines, where the other three examples here were produced
by one of about eighty. It is the Quick Start in the project's README, run
unedited:

```text
Get real tokens out of Qwen3-1.7B on TileFoundry, and make it fast.
Weights and config: <checkpoint directory>
Backend: tilelang.

Everything about TileFoundry is to be asked of the `tilefoundry` command -- do not
ask a person, do not go looking elsewhere. The model itself is yours to research.

Done when this runs from outside, prints the continuation, and reports a
tokens-per-second number measured over the whole generation:

    python run.py --prompt "Write a detailed explanation of how a GPU executes a matrix multiplication." --max-new-tokens 2048

Measure over a long generation -- 2048 new tokens, more than 2000 characters of
text. A 32-token sample is too short for the number to mean anything.
```

It names one file, `run.py`. That the work is a reference baseline first, then a
runtime twin, then `tilefoundry check` as the comparison between them — and the
shape of this directory — the agent read out of `tilefoundry tutorial` and decided
for itself.

## 3. How to use it

    python run.py --ckpt <checkpoint dir> --prompt "..." --max-new-tokens 2048

`--ckpt` is required: where the weights live is a fact about the machine, and a
default that exists on only one machine is a guess.

| flag | |
|---|---|
| `--prompt` | the text to continue; required |
| `--max-new-tokens N` | how many tokens to generate, default 2048 |
| `--device` | pin the runtime device. By default the emptiest visible one is taken, probed through Torch — an exclusive-mode card already has an owner, and only trying it says so |

The first run compiles the tilelang kernels (once, a few minutes).

    run.py                the entry point
    ref_src/              verbatim copy of the shipped `qwen3_1_7b` source -- the
                          reference, never edited
    prepare.py            write the canonical checkpoint `check --weights ckpt:DIR`
                          reads, named as the authored Module declares its weights
    fast/kernels.py       the tilelang kernels, one decode step's worth
    fast/profiles.py      the tiles, split, and stage count one accelerator can
                          launch, read off its per-block shared-memory limit
    fast/engine.py        weight packing, buffers, and the graph capture
    fast/twin.py          @runtime_module twins, so `tilefoundry check` can judge
                          the kernels against the reference
    fast/test_kernels.py  the torch spelling of every kernel -- the interface they
                          were written against
    fast/arbitrate.py     an independent f64 reference, for the one disagreement
                          in §4 that `check` cannot settle
    fast/teacher_check.py forces 256 positions through HF and this engine, and
                          reports where their argmaxes part

### Working with `check`

`check` reads a checkpoint directory by the names the *authored Module* declares,
with no alias table, so `ref_src/model.py`'s names are not the published
checkpoint's. `prepare.py` bridges that:

    python prepare.py --ckpt <published dir> --out <prepared dir>

Then a twin function is judged by selecting it **through the root**, so the
resource is scoped to `layer0.` and the layer weights resolve:

    cd fast
    python -m tilefoundry.cli check twin.py:RootTwin.layer0.self_attention \
        --weights ckpt:<prepared dir> --inputs random --dim ctx_len=16 \
        --out 'output[0]' --fn cosine --min 0.999 \
        --out 'output[1]' --fn cosine --min 0.999 \
        --out 'output[2]' --fn cosine --min 0.999

Selecting `LayerTwin` directly scopes the resource to the bare prefix and loses
`layer0.`. Each `--out` must be followed immediately by its `--fn`, and a tuple
return is addressed by position (`output[0]`), not by the names the code gives
them.

### Why it is shaped this way

The authored reference hands each step's key and value back for the caller to
`torch.cat` on. That is right for a reference — it keeps every shape expressed in
`ctx_len` alone — but the cache buffer then moves every step, and a CUDA graph
records addresses. So the engine takes the other form the migrate page names: a
cache of fixed capacity whose write window advances, with the position in a
one-element device tensor.

Everything a step needs then has a fixed address, so all 254 kernels are captured
once and replayed. The last kernel writes the sampled token back into the input
slot, and while the prompt still has a token left it feeds that one instead — so
one capture walks the prompt and continues past it with **no host round trip
anywhere in the loop**, including no sync to read the token back.

Decode is one token, so every projection is a GEMV: pure streaming, no reuse.
`q|k|v` and `gate|up` are packed into single matrices at load, because the cost of
a GEMV is the block count it can fill, not its arithmetic. Split-K supplies the
rest of the parallelism, and its f32 partials are reduced by the *consumer* — the
attention merge lands inside `o_proj`, and `silu(gate) * up` inside `down_proj`, so
neither is a launch of its own.

## 4. Where it stands

**Measured, on the environments above**, at four levels, each answering something
the level before it cannot. Both columns are the same commands; the only thing
that changes between them is which accelerator the tiles were read from.

1. **Every kernel against a torch statement of the same thing**, at production
   dimensions. All exact or within one bf16 rounding — reproduced on the C500 on
   the narrow tiles it actually launches, and on the H200 on the wide ones.
2. **`tilefoundry check` against the authored HIR** — the comparison the optimize
   page asks for. All four decoder-layer functions and all three root functions
   pass on the C500 at `ctx_len=16`; the H200 run additionally swept 0 / 1 / 255 /
   1024 and checked the whole model in one decode step on all 57 outputs (logits
   cosine 0.999951). The attention function is the one that is not exactly 1: the
   twin disagrees with the reference by the amount level 3 exists to settle.
3. **An independent f64 reference**, because `check` says outright that a FAIL
   "proves disagreement, not which side is closer to truth". On the C500 over a
   255-position cache, where the twin and the reference differ on attention, the
   twin's error against f64 is **2.56e-3 vs the reference's 4.96e-3** — 1.9x
   closer. (The H200 measured **3.4e-3 vs 8.6e-3**, 2.5x; the ratio is the same
   story, the absolute sizes move with the context extent the sample was drawn
   at.)
4. **Against Hugging Face on the real checkpoint** — the L3 bar. Teacher-forced
   on 256 positions of natural text, **255/256 positions agree** — the same
   number on the C500 as on the H200, reproduced by `fast/teacher_check.py`. The
   one miss is the bf16 tie described below, and there the implementation picked
   the token the text actually continues with.

   Position-by-position agreement is a sharp test that only means something
   alongside the text it was run on. On arbitrary token ids the two bf16 forward
   passes sit near ties and the argmax flips where the reference's would not —
   the same C500 harness scores 246/256 on synthetic ids, versus 255/256 on
   natural text. The divergence there is the numerics, not a bug in either side.

The same authored HIR run through the evaluator instead of this twin decodes at
**14.8 tok/s**, so the twin is about 41x it.

### What the C500 run cost

The full 2048-token generation on one C500:

    python run.py --ckpt <checkpoint> --prompt "..." --max-new-tokens 2048

    174.4 tok/s (2048 tokens in 11.742s, 5.733 ms/token)
      device cuda:0  |  prompt 13 tokens, prefill 67.5ms  |
      load+compile 70.4s  |  10027 characters generated
      tiles (128, 32, 8, 128) split 64 stages 2

That is 3.5x slower than the H200's 612.5 tok/s, down from 5.1x before the tiles
were swept. The step streams the same 3.44 GB of weights, so the gap is bandwidth
and staging, not arithmetic: the C500's measured streaming read is ~1570 GB/s
against the H200's ~4.8 TB/s stated, a 3.1x ratio that alone accounts for most of
it. The rest is the narrow tiles.

The tiles were swept on the C500 rather than guessed. The first pass took the
narrowest shapes that fit under the 64 KiB ceiling, which is not the same as the
fastest: `BN=128`/`BK=32` tiles run every projection 1.3x to 2.0x the rate of the
`BN=256`/`BK=32` ones, because a block that stages 8 KiB per step pipelines
better than one that stages 16 KiB with half as many blocks to hide its ramp.
`down` gained 2.0x (390 -> 785 GB/s), `o` 2.0x (330 -> 648) and the head 1.7x
(452 -> 767) from `BK=64` to `BK=32` at `BN=64`. Each of those is measured with
the engine's own arguments, not a bare `gemv`, since `o` and `down` are the fused
variants. The whole step is now 5.73 ms against a 2.19 ms streaming floor, so the
C500 runs at 38% of its own roofline, where it started at 26%.

`load+compile` is dominated by tilelang compiling the 254-kernel step; it is a
one-time cost under the graph capture.

### The two deliberate departures from the reference

Both move toward the published model, which is what level 3 and 4 measure:

- **The `1/sqrt(head_dim)` factor is applied after the dot product, in f32.** The
  reference multiplies it onto `q` in bf16 first, rounding every entry a second
  time; the exponential downstream turns that into percent-level error on the
  attention weights. HF scales after. This is most of the 2.5x in level 3. It is a
  fact about kernels that hold the score in bf16, not about the description: the
  authored HIR run through the Evaluator is unchanged either way, measured.
- **Attention probabilities are bf16 into the V product**, which is exactly what
  HF's attention does. Adopting it moved HF agreement from 253/256 to 255/256.

### The one remaining disagreement with HF

At the first generated token HF's bf16 logits for the two candidates are
**exactly equal** (22.625 and 22.625), so `argmax` picks the lower index. This
implementation keeps f32 logits, which resolve a real 0.11 gap, and picks the
other. Neither is wrong; HF's output dtype simply cannot represent the
distinction. Every other position in a 256-token teacher-forced comparison agrees.

The C500 scores the same 255/256, and its single miss is the same event at a
different position: at position 90 HF's bf16 logits for `' the'` and `' how'` are
**exactly tied at 22.625**, so its argmax falls to index order and picks `' the'`,
while this implementation's f32 logits resolve the pair and pick `' how'` — the
token the text actually continues with. Same shape as the H200 result: the
disagreement is HF's output dtype, not the implementation's arithmetic.

### Three TileLang findings worth keeping

Each cost real time to locate and each is a cliff, not a gradient:

- **`from __future__ import annotations` breaks `@T.prim_func`.** Buffers are
  declared from parameter annotations, and PEP 563 hands the builder strings
  evaluated without the enclosing factory's closure — so the dimensions the
  factory exists to bind are exactly what fails to resolve.
- **`T.atomic_min` on shared memory costs 18 ms** where a `T.reduce_max` costs
  2 us. Argmax is written here as two max-reductions instead: the winning value,
  then `BN - j` over the entries attaining it, whose max is the lowest winning
  index — the same tie-break `torch.argmax` reports.
- **Reducing a GEMV accumulator in place costs two orders of magnitude.** Layout
  inference replicates the fragment across all threads to satisfy both uses, which
  spills it: 19 ms instead of 165 us. Staging through shared memory and reducing a
  fresh fragment fixes it. The same conflict has no workaround when the reduction
  is over the full hidden size, which is what stopped the residual-norm folds.

### Where the time goes

Marginal in-graph cost per decode step, at 1024 context:

| | per call | x | step | rate |
|---|---|---|---|---|
| `gate_up` GEMV | 14.1 us | 28 | 396 us | 3.6 TB/s |
| `down` GEMV (+silu) | 7.9 us | 28 | 221 us | 3.2 TB/s |
| `lm_head` (+argmax) | 165 us | 1 | 165 us | 3.8 TB/s |
| attention | 5.6 us | 28 | 156 us | — |
| `qkv` GEMV | 4.9 us | 28 | 138 us | 3.4 TB/s |
| `o` GEMV (+combine) | 4.3 us | 28 | 121 us | 1.9 TB/s |
| norms, rope | ~2 us | 84 | 165 us | — |

The GEMVs are at the streaming roofline — a sweep over block counts and split-K
factors found nothing better than 1% over the shapes in use, and block count
barely moves them. The remaining gap to the 3.44 GB / step memory floor is
per-kernel ramp and drain, so the only lever left is kernel *count*: the two
residual norms are single-block kernels costing ~1.9 us each of near-pure latency,
and folding them into the following GEMV is worth ~6-10% but is what the
layout-inference cliff above blocks.

### Where the time goes on the C500

The same breakdown for the retuned narrow tiles, launched with the engine's own
arguments (`ns = 33`, the o/combine merge over the real attention splits). Rate is
the kernel's weight bytes over its wall time:

| | per call | x | step | rate |
|---|---|---|---|---|
| `gate_up` GEMV | 65.0 us | 28 | 1820 us | 774 GB/s |
| `down` GEMV (+silu) | 37.3 us | 28 | 1044 us | 675 GB/s |
| `lm_head` (+argmax) | 809 us | 1 | 809 us | 769 GB/s |
| `qkv` GEMV | 27.0 us | 28 | 756 us | 621 GB/s |
| `o` GEMV (+combine) | 22.2 us | 28 | 622 us | 378 GB/s |

The five weight-streaming kernels account for 5.05 ms of the 5.73 ms step. Read the
rate column as a lower bound: these are single launches timed one at a time, so
each carries the ~10 us launch ramp the captured graph pays once. The smaller the
stream, the more the ramp dominates — `o` moves the least weight of any projection
(8.4 MB, a sixth of `gate_up`) and so reads worst at 378 GB/s, and 9.2 us of its
22.2 us is the log-sum-exp merge over the engine's 33 attention splits, which the
same GEMV at `ns = 4` does in 13.0 us. That merge is memory-bound on the partials,
and shrinking `ns` means a coarser attention split — which the `attn_partial` tile
cannot afford, since a wider score tile overruns the 64 KiB ceiling. So it stays.

The remaining 0.68 ms covers the 115 launches the table does not list — `embed`,
the pre-stack norm, `qk_rope_cache`, `attn_partial`, both residual norms, and
`sample_step`, once per layer where applicable, plus one at the ends. That is
~5.9 us each, close to a bare launch, so none of them is a tiling problem: they
read a few KB apiece and are bounded by the accelerator's fixed per-launch ramp.
The only lever left is their *count*, and the two residual norms are already
folded into the kernels around them.
