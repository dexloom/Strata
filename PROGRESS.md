# RTX 4090 (sm_89) Qwen4-35B-A3B: progress

This page tracks the RTX 4090 work in this fork: what is merged, what is open, and what still needs a run on the card.
It covers the `STRATA_RTX40_Q4` path only.

Last update: 2026-12-21.

## Where things stand

| Step | State | What it is |
|---|---|---|
| PR #1 | Merged to `main` on 2026-12-21 (`d9451fc`) | The `STRATA_RTX40_Q4` path: kernel unlocks, VRAM PLE table, FP8 prompt GEMM, L2 pinning, GSQ-RCO coverage. |
| Review of PR #1 | Done, static | Twelve findings from reading the code. One was confirmed by a host test. None was measured on a card. |
| PR #2 | Open, Draft | The findings that need no card to fix. Listed below. |
| Card measurements | Not started | Everything in "Needs the card" below. |

## What PR #2 changes

Nothing in PR #2 was compiled with CUDA or run on a GPU. It was written on a Mac. It must be built and run on the
RTX 4090 before it is merged.

| Change | File | Default path |
|---|---|---|
| The FP8 prompt GEMM asks cuBLASLt for its algorithm once per shape, not once per product. A shape with no FP8 algorithm is remembered and skipped. | `engine/src/prefill/gemm_ada_fp8.cuh` | Same result, less work |
| A weight that is already cached as FP8 is no longer dequantized to FP16 first. | `engine/src/prefill/gemm.cu` | Same result, less work |
| A weight that did not fit the FP8 cache is not tried again on every product. Before, each product paid a dequantize and a `cudaMemGetInfo` call for nothing. This matters most on a 24 GB card. | both files above | Same result, less work |
| The same address with a different matrix replaces the cached entry. Before, the old entry was kept and the new buffers leaked. | `engine/src/prefill/gemm_ada_fp8.cuh` | Fix |
| `STRATA_RTX40_Q4_FP8_TAIL=1` (new, opt-in): a prompt chunk whose length is not a multiple of 16 can use FP8 for all rows but the last 1 to 15. | `engine/src/prefill/gemm.cu` | Unchanged unless set |
| The K-quant tile line for 100 to 144 SMs applies only to an RTX 40 card under `STRATA_RTX40_Q4`. PR #1 had widened it for every card of the class, the A100 included. `STRATA_RTX40_Q4_KQ_TILE=0` turns it off. | `engine/include/strata/prefill/fused_tile_rule.hpp`, `engine/src/prefill/moe_fused_iq.cu` | RTX 4090: as after PR #1. Other cards: as before PR #1 |
| The `STRATA_RTX40_Q4` request is read once at start, as the RTX 30 one is. It was six `getenv` calls per question. | `engine/include/strata/core/rtx40_q4.hpp` | Same result |
| The settings register and the settings page list the switches PR #1 and PR #2 added: 18 entries, nothing else touched in the register. Switches read through `rtx40_q4_feature_exact` / `_fast` are not seen by the register's scan and are still missing. | `terminal/data/settings-register.json`, `docs/SETTINGS.md` | Not engine code |

### Why the FP8 tail switch is opt-in

The FP8 path takes row counts that are a multiple of 16 only. So after PR #1 a prompt of 2,047 tokens does not use
FP8 at all, and a prompt of 4,458 tokens uses it for its first 4,096-token chunk only. This is read from the guard in
`gemm.cu`. It was not measured.

Turning FP8 on for every prompt length changes the numbers of most prompts, because FP8 is lossy. That needs a KLD
run first. So the switch is off until it is measured.

## Checks run for PR #2

| Check | Result | Where |
|---|---|---|
| `fused_tile_rule_test` on `main` after PR #1 | Fails: 165,240 wrong cases | macOS arm64, Apple clang, host only |
| `fused_tile_rule_test` with PR #2 | Passes: 0 wrong | same |
| FP8 cache logic against counting stand-ins for CUDA and cuBLASLt | Passes: 33 check statements, 0 failed | macOS arm64, host only. Not `nvcc`. Not the real libraries. |
| Host build and tests (`cpu-check` preset, `ninja -k 0`, `ctest`) | 223 of 226 tests pass, `fused_tile_rule_test` and `nv_defaults_test` among them. Two tests do not build on macOS arm64 (`dp4a_rdna1_host_test`: AMD inline assembly; `split_convert_parallel_test`: `O_DIRECT`). `kpack_path_test` fails on `exe_dir()`. None of the three includes a changed file. They were not re-run on `main`. | macOS arm64 |
| `python tools/check --only cmake-cpu` | Fails, because it stops at the first of those build errors. | macOS arm64 |
| `python tools/settings_register.py --check` and `tools/test_settings_register.py` | Pass (20 tests). Without the new register entries one test fails. | macOS arm64 |
| `python tools/check_no_ggml.py --sources` | 0 problems | macOS arm64 |
| `python tools/check --only docs` | 6 of 7 parts pass. The release manifest part fails: `CMakeLists.txt` says 0.1.88 and `docs/data/release.json` says 0.1.87. That mismatch was there before this work. | macOS arm64 |
| Metal build, Python test steps, app steps of `tools/check` | Not run | - |
| CUDA build | Not run | No CUDA toolkit on the machine used |
| Any run on an RTX 4090 | Not run | No card |

## Needs the card

These are findings from reading the code. They are unconfirmed until measured. Each has a switch, so each can be
compared on one binary against `STRATA_RTX40_Q4=0`.

| Item | Why it is open | How to compare |
|---|---|---|
| Shared-expert fusion is on by default | The author of the RTX 4090 pull request on the alesha-pro fork (#48) measured this kernel family slower on an RTX 4090 and left it off. | `STRATA_MOE_SH9=0` against unset. Micro-bench: `native_grouped_parity --bench --sh9-only`. |
| MMVQ row tables for 128 SMs | They are the RTX 4070/4080 table, the RTX 50 table and the RTX 3090 Ti prefetch table. No table was made on an RTX 4090. | `STRATA_RTX40_Q4_MMVQ_IL58=0`, `STRATA_RTX40_Q4_MMVQ_PF=0`. New tables: `mmvq_il_parity --bench --emit-table`. |
| DFlash2 GEMM schedule | It reuses the RTX 5090 winners. | `STRATA_RTX40_Q4_DF2_GEMM=0`. Micro-bench: `dflash2_gemm_bench`. |
| L2 pinning | The window is set on a stream, and verify runs as captured graphs. The engine's own priority code sets attributes per graph node because capture does not always copy them. If it does apply, it holds 36 of 72 MiB of L2. | `STRATA_RTX40_Q4_L2_PERSIST=0` |
| K-quant tile for 128 SMs | No one-layer table for a card of this size. | `STRATA_RTX40_Q4_KQ_TILE=0` |
| Q8_0 hoisted rows | The row thresholds come from an RTX 3090. | `STRATA_Q8_HOIST=0` |
| FP8 for every prompt length | See above. | `STRATA_RTX40_Q4_FP8_TAIL=1`, speed and KLD |
| FP8 against the RTX 30 int8 prompt GEMM | Q8_0 weights are exact in int8. E4M3 keeps three mantissa bits. The int8 path is in the tree but is for sm_86 only. | Needs a code change first |

## Not ported from the RTX 30 path

The RTX 30 path also changes drafting and serving. The RTX 40 path does not have these yet: the suffix index v2,
the suffix automaton drafter, the speculation-depth selector, and the slot and KV serving defaults
(`engine/src/program/generate.cpp`, the `STRATA_RTX30_Q4_SUFFIX`, `_SAM`, `_SPEC_EV`, `_SLOT_DIRECT`, `_SHARED_KV`
lines). `STRATA_SM89_PERF=1` turns on a related built-in set and is worth one comparison before any code is written.

## Measurement gaps in PR #1

- The table in PR #1 compares against engine 0.1.79. The branch sits on 0.1.88. So the gains are not all from PR #1.
- Only one switch has its own comparison: PR #1 says the vocabulary-head bitplane lost 9.3% and left it off.
- The bit-identical check ran in exact mode. Exact mode turns off the lossy parts that give the speed.

The next measurement should be a same-day comparison on one binary: `STRATA_RTX40_Q4=0`, then unset, then each
`STRATA_RTX40_Q4_*` switch off in turn, decode and prefill both.
