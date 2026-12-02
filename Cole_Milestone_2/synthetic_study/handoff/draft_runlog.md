## Run log and cuts

All times are local (2026-11-17). Hardware: Cole's MacBook (8 cores, 8 GB RAM), CPU only. Every seed is checkpointed
(`results/raw/<exp>_s<seed>_*.parquet`, with `_metrics` written last and atomically), so a crash only loses seeds in flight.

**Smoke tests.**
- 16:18–16:22: 5 seeds of `main` (ridge + xgb), 3 of `main_gru` and 3 of `scarce15`, all with exp prefix `smoke_`, which the analysis excludes.
  No crashes, and train/test storm overlap was 0 in every fold. Baseline within-storm ρ ≈ 0.42–0.50, the same range as Cole's real-data M2 (ρ ≈ 0.48 at 48 h).
- Three fixes came out of the smoke run:
  1. The first discriminator (XGBoost, random split) gave AUC = 1.0 for `perturb`, because forecast R34 is storm-constant and acts as a fingerprint.
     It now uses storm-grouped cross-fitting (`disc_auc_grouped_xgb`).
  2. Grouped cross-fitting inverts below 0.5, so a propensity AUC was added as the primary measure (logistic regression on quadratic features, random split).
     That one is still ≈ 1.0 for `redraw`, which is drawn from exactly the true error process, so the AUC is reported as confounded by storm identity (see §8).
  3. The compute-matched control `baseline_long` was added, so the pretrain → fine-tune methods (M3, M4) are not credited for extra training steps.
- 16:27–16:30: 2-seed rerun of `smoke_main` (plus 1 `smoke_main_gru`) confirmed the fixes.

**Full run.**
- 16:31: started all four experiments at 200 seeds each, 8 workers (`montecarlo.py`, one spawn process per seed).
- 16:36: **cut 200 → 100 seeds per experiment.** With 8 seeds in parallel (and other chats' test scripts on the same machine), a `main` seed took
  ~250 s instead of ~110–130 s in the smoke test. 200 seeds × 4 experiments would have run ~2.5 h on their own, over the 2.5 h total budget.
  The full ratio sweep (0.5, 1, 2, 5, 10) and every method were kept, so only the number of seeds was cut. The 8 seeds already finished were kept;
  the 8 in flight were killed and rerun.
- 16:37–16:47: **attempted offload.** Eight "remote" agents were launched to run seeds 100–199 and the GRU/scarcity blocks on cloud machines
  (code pushed to branch `cole-synthetic-study`). Remote agents are not available on this account, so all eight fell back to local
  worktrees and started 8-worker Monte Carlo runs on the same Mac (load average ~43 on 8 cores). They were stopped at ~16:47 and their
  22 orphaned worker processes were killed. They produced **no results** (no seed finished, nothing pushed to any results branch), and their worktrees were removed.
  Cost: ~7–10 min of lost throughput on the main run. Seeds finishing in that window averaged ~316 s, against ~188 s afterwards.
- Per-seed wall time for `main` (each seed sharing the machine with 7 others): before 16:36 ≈ 251 s; 16:36–16:48 ≈ 229 s;
  16:48–16:55 (contention) ≈ 316 s; after 16:55 ≈ 188 s. `main_gru` and `scarce*` timings: TBD.
- No seed failed or errored (`ERROR` count in `results/progress.log` = 0 as of 17:08).

**Final seed counts.**

| exp | seeds | models | ratios |
|---|---|---|---|
| main | TBD (target 100) | ridge, xgb | 0.5, 1, 2, 5, 10 (+ physics flat/steep at 1, 5) |
| main_gru | TBD (target 100) | gru | 1, 5 |
| scarce30 | TBD (target 100) | ridge, xgb | 1, 5 |
| scarce15 | TBD (target 100) | ridge, xgb | 1, 5 |

Total Monte Carlo wall time: TBD (16:31 → end of scarce15). Stats + figures: ≈ 25 s (stats.py ~11 s, report.py ~13 s).
