# Working ideas (not started)

Ideas for better deep-learning models and latent-variable models, written down 2026-12-06 so they can be turned into
hand-off plans later. Nothing here has been run. Each file says what the idea is, why it might work, how to test it
and what it costs.

| # | Idea | What it could improve | Chance | Cost |
|---|---|---|---|---|
| 1 | [TabPFN, a pretrained transformer for small tables](1_tabpfn.md) | A deep-learning model that matches XGBoost; a better average of models | Best of the four | About a day, mostly GPU time |
| 2 | [Latent storm factor](2_latent_storm_factor.md) | The 80% ranges and state totals (not the 66.5%) | Good | A few days |
| 3 | [Deep-learning gust correction](3_gust_correction.md) | The remaining gap: local weather | Moderate | Weeks; large downloads; GPU |
| 4 | [Typhoons and other extra storms](4_typhoons.md) | More training storms, or a replication abroad | Low for accuracy; fair as a replication | Weeks (new data pipeline) |
| 5 | [From the literature](5_from_literature.md): P-Surge storm surge in the headline model; "captured burden" metric; archived AI weather forecasts | Coastal counties; a decision-relevant headline | P-Surge: worth a quick test | P-Surge under an hour; metric minutes |

## Why deep learning keeps tying or losing here

- There are only 46 storms (10,567 county-storm pairs). Networks trained from scratch on that much data lose to trees:
  the Milestone 2 GRU tied XGBoost, and Anthony's CNN and transformers did worse.
- So the ideas worth trying do at least one of these:
  - come **pretrained** (#1)
  - learn from **data other than the 46 storms' outages** (#3)
  - do a job XGBoost is **bad at**, such as uncertainty (#2)
- **Where the error is:** perfect weather adds about 7 hit points at 12 h; a perfect storm path adds nothing. Accuracy
  ideas should aim at local weather. See `WHAT_HELPED.md`.
- **Where the room is:** at 12 h the model is within about 1–2 points of error removed of perfect information. At
  36 h before landfall the gap is about 17 hit points (56.7 → 73.5%) and 8 points of error removed (62.7 → 70.6%).
  New deep-learning accuracy work should target 36–72 h, the leads crews need for staging.

## Ideas to skip (the data already says no)

- **A hidden "fragility" number per county** (county embeddings). A county's error doesn't repeat from storm to storm
  (correlation −0.04, model_fixes error audit), so there is nothing for it to learn.
- **Bigger networks trained from scratch** on the 46 storms.
- **More U-Net outline inputs.** The add test failed (`unet_features/REPORT.md`): −0.4 error removed, −2.2 hit.

## Current state to compare against (from `WHAT_HELPED.md`)

- **Headline:** 12 h before the storm reaches each county, 66.5% density-weighted hit (random 8.7%), 68.1% error
  removed. Harness: `model_fixes/best_short.py`.
- **Not yet adopted:** Anthony's average of the headline and three logit-target models, in `best_model/`: 68.9% hit /
  69.7% error removed, +1.7 (range +0.1 to +3.3).
- **Noise level:** the hit rate moves 2–3 points with the random seed alone (`pcs/`). Judge ideas on error removed
  with storm-bootstrap ranges, and over several seeds.
