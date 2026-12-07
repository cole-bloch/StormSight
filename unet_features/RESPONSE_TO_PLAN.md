# Response to PLAN.md: U-Net outlines in the outage model

Cole, the plan is implemented and run. Short version: **the U-Net outlines do not help the outage model, and
under the rule we set beforehand they are not kept.** The swap test had nothing to measure, because the model
does not need NHC's "storm right now" inputs in the first place. Full details are in
`unet_features/REPORT.md`.

## Results (B 12 h, 46 storms, density-weighted)

| Variant | Hit rate (random 8.7%) | Error removed | Change in error removed vs FULL (95% range) |
|---|---|---|---|
| FULL (headline, as rebuilt here) | 66.0% | 67.7% | |
| ADD (+ 11 U-Net inputs) | 63.7% | 67.4% | −0.4 (−1.4 to +0.8) |
| ADD-STATE (+ 7 storm-state inputs) | 66.5% | 67.7% | 0.0 (−0.7 to +0.7) |
| ADD-placebo (another storm's outlines) | 67.7% | 67.5% | −0.3 (−1.1 to +0.5) |
| DROP (without NHC's 5 inputs) | 64.2% | 68.1% | +0.3 (−0.8 to +1.6) |
| SWAP (DROP + U-Net) | 62.6% | 67.7% | −0.1 (−1.4 to +1.4) |
| SWAP-placebo | 65.1% | 68.2% | +0.5 (−0.8 to +1.8) |
| NOAA-SWAP (not a forecast) | 64.9% | 68.4% | +0.7 (−0.1 to +1.8) |

## Decisions under section 7

- **Keep ("do no harm"): no.** The error-removed range reaches above 0 (+0.8), but the hit rate is down 2.2
  points and the limit was 1.
- **"The U-Net helps": no.** It fails the standard rule, and the placebo does the same as the real outlines.
- **Headline stays FULL.** No real-time rerun was needed, since ADD was not kept.
- **Swap test: no recovery figure.** FULL − DROP is −0.3 points of error removed (−1.6 to +0.8), not clearly
  positive, so by the plan's own rule the share recovered is not reported. Even NOAA's recorded rings add
  nothing clear over DROP (+0.3, −0.9 to +1.7).

## Checks (section 8)

- Checks 2 to 6 pass: 10,567 rows; 88.2% of pairs have a frame at most 6 h old, median age 2 h, as you
  measured; no look-ahead; all 46 storms in `folds.csv`; U-Net vs NOAA 34 kt radius correlation 0.59; ADD
  run twice is identical.
- **Check 1 passes only in part, and you should know why.** Your tables and caches are not in git, so I
  rebuilt them from your code. FULL matches my rebuilt `pred_best_B12.parquet` exactly, but it scores
  **65.95% / 67.75%, not your 66.51% / 68.09%.**
  - Storm-wide tables match your committed curve exactly at 7 of 9 leads (48 h and 3 h differ), and A 12 h +
    gust fill matches `best_short.csv` to every digit.
  - Per-county tables match exactly at 72, 48 and 36 h and differ slightly at 24 h and shorter.
  - One cause found: `soil_county()` in `short_lead/build_lead.py` silently falls back to an earlier hour
    when a HRRR download fails, and caches the result. Three of my downloads had done that. I fixed those and
    verified all my soil values against fresh downloads. The rest of the gap I could not trace; your caches
    may hold the same kind of fallback. It might be worth checking yours the same way.
  - I did not stop at this check, because every comparison is paired against FULL on the same table and the
    gap (0.3 to 0.6 points) is far inside every range.

## Things I added beyond the plan

- **Ten-seed check (`seeds.py`).** A separate stability check showed the hit rate moves 2 to 3 points with
  XGBoost's seed alone, and the keep rule depends on hit rate. With seeds 0 to 9, ADD has a lower hit rate
  than FULL every time (mean −2.1) and lower error removed 9 times of 10. ADD-STATE is neutral (mean −0.8
  hit, −0.1 error removed). So the "no" is not seed luck, and it is the four county-position inputs that
  cost hit rate.
- **Map inputs.** The saved U-Net maps are on my machine, so I also tried the ring probability at each
  county's own pixel, to cover the "equivalent radius ignores shape" caveat. ADD-MAP: 66.5% hit, −0.3 error
  removed (−1.5 to +0.9). No help. This was chosen after seeing the main results, so treat it as exploratory.
- **B 6 h and A 12 h, for information:** ADD is +0.1 (−1.1 to +1.4) and −0.7 (−1.7 to +0.1) error removed.
  Same picture.

## Deviations from the plan

- The plan said to stop if a check failed and to leave the maps alone unless you asked. Anthony's
  instruction was to go ahead on both.
- `WHAT_HELPED.md` is updated: the add test under "Did not help", the swap test under "Checks".
- New code is only in `unet_features/` (plus `cate/` and `pcs/`, below). Nothing in `model_fixes/` or
  `short_lead/` was edited, and nothing runs the U-Net or PyTorch.

## Two related results from the same session

- **CATE score with 34 / 50 / 64 kt thresholds (`cate/`), asked for by the professor.** Counties inside
  NOAA's wind zones really have 9.5 / 26.3 / 66.7 more customers out per 100. The 12 h model forecasts 57% /
  50% / 62% of that step. Scored the same way, the U-Net's own zones capture 60% / 78% / 93% of what NOAA's
  zones do; its 34 kt zone is about twice too large after landfall.
- **Stability check (`pcs/`, after Yu & Kumbier 2020).** 45 of 48 one-at-a-time changes to the model predict
  about as well as the headline. One of them is worth a proper test: a logit target gave +1.6 error removed
  (−0.5 to +3.9) and recovered 80% / 74% / 93% of the wind-zone step, in a single run.

## My reading

- The outage model already has a gust forecast at every county, and that is its top input in every run.
  Ring sizes, from the U-Net or from NOAA itself, tell it nothing new.
- For the write-up: the U-Net works as a storm-outline model (its 64 kt zone separates outages almost as
  well as NOAA's), but it should be presented as its own result, not as an input that improves the outage
  forecast.

Everything is on branch `anthony-unet-features` (from `model-fixes`), not committed yet.
