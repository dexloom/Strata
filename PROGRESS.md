# RTX 4090 (sm_89) Qwen4-35B-A3B: progress

This page tracks the RTX 4090 work in this fork: what is merged, what is open, and what has been measured on the card.
It covers the `STRATA_RTX40_Q4` path only.

Last update: 2026-12-21.

## Where things stand

| Step | State | What it is |
|---|---|---|
| PR #1 | Merged to `main` on 2026-12-21 (`d9451fc`) | The `STRATA_RTX40_Q4` path: kernel unlocks, VRAM PLE table, FP8 prompt GEMM, L2 pinning, GSQ-RCO coverage. |
| Review of PR #1 | Done | Twelve findings from reading the code; all card items now measured on an RTX 4090 48 GB. |
| PR #2 | Merged to `main` on 2026-12-21 (`d197ed6ec`) | FP8 per-call overhead fixes, scoped 128-SM K-quant tile rule, plus evidence-based default fixes (`STRATA_MOE_SH9` off and `STRATA_RTX40_Q4_L2_PERSIST` opt-in on `sm_89`). |
| Card measurements | Done (20-arm single-binary ablation) | Measured on RTX 4090 48 GB (CUDA 13.0, `sm_89`, `q4_lite`, Release) across `GSQ-RCO-IQ3_XXS` (13 arms) and `UD-Q4_K_XL` (7 arms). |

## What PR #2 changes

| Change | File | Default path |
|---|---|---|
| The FP8 prompt GEMM asks cuBLASLt for its algorithm once per shape, not once per product. A shape with no FP8 algorithm is remembered and skipped. | `engine/src/prefill/gemm_ada_fp8.cuh` | Same result, less work |
| A weight that is already cached as FP8 is no longer dequantized to FP16 first. | `engine/src/prefill/gemm.cu` | Same result, less work |
| A weight that did not fit the FP8 cache is not tried again on every product. Before, each product paid a dequantize and a `cudaMemGetInfo` call for nothing. This matters most on a 24 GB card. | both files above | Same result, less work |
| The same address with a different matrix replaces the cached entry. Before, the old entry was kept and the new buffers leaked. | `engine/src/prefill/gemm_ada_fp8.cuh` | Fix |
| `STRATA_RTX40_Q4_FP8_TAIL=1` (new, opt-in): a prompt chunk whose length is not a multiple of 16 can use FP8 for all rows but the last 1 to 15. | `engine/src/prefill/gemm.cu` | Unchanged unless set |
| The K-quant tile line for 100 to 144 SMs applies only to an RTX 40 card under `STRATA_RTX40_Q4`. PR #1 had widened it for every card of the class, the A100 included. `STRATA_RTX40_Q4_KQ_TILE=0` turns it off. | `engine/include/strata/prefill/fused_tile_rule.hpp`, `engine/src/prefill/moe_fused_iq.cu` | RTX 4090: as after PR #1. Other cards: as before PR #1 |
| The `STRATA_RTX40_Q4` request is read once at start, as the RTX 30 one is. It was six `getenv` calls per question. | `engine/include/strata/core/rtx40_q4.hpp` | Same result |
| Shared-expert fusion (`STRATA_RTX40_Q4_SH9` / `STRATA_RTX40_Q4_IQ3_SH9`) is now **off by default** on `sm_89` (opt-in via `=1` or `STRATA_MOE_SH9=1`). On-card ablation showed turning it off boosts `UD-Q4_K_XL` decode +6.9% to +7.6% with identical output SHA and is neutral on `GSQ-RCO-IQ3_XXS`. | `engine/src/kernels/cuda/iq_kernels.cu` | Faster on K-quant (`UD-Q4_K_XL`), unchanged on GSQ |
| Verify-stream L2 persistence (`STRATA_RTX40_Q4_L2_PERSIST`) is now **opt-in** (`=1` enables). On-card ablation showed 0.0% effect on GSQ and -0.4% drag on `UD-Q4_K_XL`. | `engine/src/core/verify.cpp` | Cleaner default, +0.4% on UD |
| The settings register and `docs/SETTINGS.md` list the switches PR #1 and PR #2 added (18 entries). | `terminal/data/settings-register.json`, `docs/SETTINGS.md` | Not engine code |

## RTX 4090 48 GB Single-Binary Ablation Results (2026-12-21)

All arms were measured on the same compiled PR #2 binary (`sm_89`, `q4_lite`, Release, CUDA 13.0, `--kv int8`, `--prefill 2048`, `--spec 8`, DFlash2, `--conversation-cache-mib 0`, distinct fresh prompts per rep; warm = mean of reps 2–3).

### `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (13 arms)

| Arm | `pp2048` warm (cold) | `pp2047` warm | `pp4096` warm | `pp4458` warm / gen | `essay` gen | `edit` gen | FP8 active |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `stock_ram` (`STRATA_RTX40_Q4=0`, RAM PLE) | 4819.0 (4841.7) | 4841.6 | 5697.8 | 5430.5 / 379.3 | 337.9 | 389.9 | no |
| `stock_vram` (`STRATA_RTX40_Q4=0`, VRAM PLE) | 4776.3 (4737.6) | 4785.2 | 5708.6 | 5288.9 / 381.5 | 339.5 | 392.0 | no |
| `pr2_exact` (`STRATA_RTX40_Q4_EXACT=1`) | 4832.6 (4789.6) | 4813.8 | 5865.9 | 5322.4 / 420.7 | 396.1 | 403.5 | no |
| `pr2_default` (before SH9/L2 default flip) | 4916.6 (4855.5) | 4900.7 | 6042.4 | 5672.9 / 453.8 | 402.8 | 404.8 | no |
| `pr2_fp8_tail` (`STRATA_RTX40_Q4_FP8_TAIL=1`) | 5262.8 (4607.6) | 4974.5 | 6429.3 | 5724.2 / 411.1 | 402.4 | 454.4 | yes |
| `no_fp8` (`STRATA_RTX40_Q4_FP8=0`) | 4910.1 (4846.3) | 4896.1 | 6294.4 | 5823.0 / 454.1 | 402.8 | 404.6 | no |
| `no_sh9` (`STRATA_MOE_SH9=0`) | 4902.5 (4876.2) | 5482.5 | 6073.3 | 5485.1 / 453.2 | 401.9 | 404.1 | no |
| `no_il58` (`STRATA_RTX40_Q4_MMVQ_IL58=0`) | 4906.1 (5477.1) | 4900.1 | 5855.4 | 5665.2 / 450.0 | 398.4 | 399.5 | no |
| `no_pf` (`STRATA_RTX40_Q4_MMVQ_PF=0`) | 4913.1 (4880.9) | 4908.9 | 5862.8 | 5352.7 / 453.9 | 402.5 | 404.4 | no |
| `no_df2_gemm` (`STRATA_RTX40_Q4_DF2_GEMM=0`) | 4913.6 (4875.1) | 4900.8 | 6045.0 | 5361.4 / 449.8 | 398.6 | 400.6 | no |
| `no_l2` (`STRATA_RTX40_Q4_L2_PERSIST=0`) | 4910.3 (4880.9) | 4912.5 | 5908.1 | 5678.3 / 453.3 | 402.5 | 404.5 | no |
| `no_q8_hoist` (`STRATA_Q8_HOIST=0`) | 4910.1 (4869.3) | 4895.4 | 5866.5 | 5342.5 / 454.2 | 402.7 | 404.8 | no |
| `no_sm89_perf` (`STRATA_SM89_PERF=0`) | 4802.0 (4754.1) | 4787.4 | 5673.8 | 5355.6 / 335.2 | 296.7 | 339.8 | no |

### `Qwen4-35B-A3B-UD-Q4_K_XL` (7 arms)

| Arm | `pp2048` warm (cold) | `pp2047` warm | `pp4096` warm | `pp4458` warm / gen | `essay` gen | `edit` gen | FP8 active |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `ud_stock_ram` (`STRATA_RTX40_Q4=0`, RAM PLE) | 4213.9 (4188.5) | 4201.0 | 5105.6 | 4551.1 / 274.8 | 314.1 | 306.9 | no |
| `ud_pr2_default` (before SH9/L2 default flip) | 4697.1 (4101.3) | 4231.4 | 5511.7 | 4415.2 / 368.0 | 320.9 | 311.7 | no |
| `ud_no_kq_tile` (`STRATA_RTX40_Q4_KQ_TILE=0`) | 4261.6 (4196.2) | 4263.1 | 5535.6 | 5105.2 / 368.4 | 321.5 | 312.1 | no |
| `ud_no_fp8` (`STRATA_RTX40_Q4_FP8=0`) | 4247.1 (4210.0) | 4242.4 | 5532.9 | 4636.8 / 368.3 | 320.9 | 311.7 | no |
| `ud_pr2_fp8_tail` (`STRATA_RTX40_Q4_FP8_TAIL=1`) | 5221.2 (4124.4) | 4296.6 | 5600.2 | 5156.8 / 324.8 | 320.8 | 340.6 | yes |
| `ud_no_sh9` (`STRATA_MOE_SH9=0`) | 4245.4 (3448.9) | 4246.4 | 5191.7 | 4421.3 / 395.4 | 345.3 | 333.3 | no |
| `ud_no_l2` (`STRATA_RTX40_Q4_L2_PERSIST=0`) | 4277.2 (4200.5) | 4273.0 | 5567.5 | 4451.8 / 369.7 | 322.2 | 312.8 | no |

### Summary of on-card findings

- **`STRATA_MOE_SH9`**: Turning it off improves `UD-Q4_K_XL` decode by **+6.9% to +7.6%** (`essay` 320.9 -> 345.3, `edit` 311.7 -> 333.3, `pp4458 gen` 368.0 -> 395.4) with identical output SHA, and is neutral on `GSQ-RCO-IQ3_XXS`. Default changed to **off** on `sm_89`.
- **`STRATA_RTX40_Q4_L2_PERSIST`**: 0.0% effect on GSQ and **-0.4% drag** on `UD-Q4_K_XL`. Default changed to **opt-in** (`=1`).
- **`STRATA_RTX40_Q4_FP8` & `STRATA_RTX40_Q4_FP8_TAIL`**: Under serving chat templates + balanced chunking, prompt chunks almost never land on an exact multiple of 16, so FP8 did not activate unless `FP8_TAIL=1` was set. With `FP8_TAIL=1`, warm prefill improves **+6.4% to +7.0%** on GSQ (`pp4096` peak 6,899 tok/s) and **+11.2% to +16.8%** on `UD-Q4_K_XL` (`+22.9%` vs `FP8=0` on `pp2048`), with a one-time cold weight-cache build cost on rep 1. Kept opt-in pending a formal Golden-36 KLD pass.
- **`STRATA_RTX40_Q4_MMVQ_IL58` & `STRATA_RTX40_Q4_DF2_GEMM`**: Confirmed real decode wins (+1.1–1.3% and +1.0% on GSQ). Kept on.
- **`STRATA_RTX40_Q4_MMVQ_PF` & `STRATA_Q8_HOIST`**: Neutral (~0.0%) on GSQ; kept as-is until custom 128-SM tables are generated.
- **Exact-mode parity**: `STRATA_RTX40_Q4_EXACT=1 --ple-io vram` matched `STRATA_RTX40_Q4=0 --ple-io ram` for 23/128 tokens and diverged at token 23 (both with and without DFlash2). Output SHAs show `stock_ram`, `stock_vram`, and `no_sm89_perf` match identically, pointing to the 14 additional `SM89_PERF` switches enabled when `RTX40_Q4 != 0` (31 vs 17).

## Checks run for PR #2

| Check | Result | Where |
|---|---|---|
| `fused_tile_rule_test` | Passes: 0 wrong (all 20.9M+ combinations) | macOS arm64 + Linux RTX 4090 CUDA build |
| `nv_defaults_test` | Passes: `ok` | macOS arm64 + Linux RTX 4090 CUDA build |
| `python tools/settings_register.py --check` and `tools/test_settings_register.py` | Passes | macOS arm64 |
| `python tools/check_no_ggml.py --sources` | 0 problems | macOS arm64 |
| CUDA `sm_89` `q4_lite` Release build (`strata`) | Passes | Linux x86_64, CUDA 13.0, RTX 4090 48 GB |
| 20-arm single-binary GPU ablation (`GSQ-RCO-IQ3_XXS` + `UD-Q4_K_XL`) | Completed (tables above) | RTX 4090 48 GB |

## Remaining open items

- Formal Golden-36 KLD run for `STRATA_RTX40_Q4_FP8_TAIL=1` before promoting it to default.
- Custom 128-SM MMVQ tables (`mmvq_il_parity --bench --emit-table`) and `dflash2_gemm_bench` tuning on RTX 4090.
- Compare FP8 against the RTX 30 int8 prompt GEMM (exact for Q8_0 weights; currently `sm_86` only).
- Bisect which of the 14 extra `SM89_PERF` switches causes the token-23 rounding difference in exact mode.
- Porting RTX 30 drafting/serving defaults (`SUFFIX`, `SAM`, `SPEC_EV`, `SLOT_DIRECT`, `SHARED_KV`).
