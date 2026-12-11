# Idea 3: deep-learning gust correction, aimed at the remaining gap

## What it is

- **The network:** a CNN or U-Net that takes the forecast gust map (GEFS, and optionally HRRR) for a storm and
  predicts the gust that actually happened. Targets: HRRR analysis or ERA5 gust, checked against ASOS station
  reports.
- **The pipeline:** the corrected gust at each county then goes into the outage XGBoost as an input.
- **Background:** neural networks that correct weather forecasts are an established method, e.g. Rasp & Lerch
  2018, "Neural networks for postprocessing ensemble weather forecasts".

## Why it might work

- **It targets the known gap.** At 12 h, the real storm path adds nothing (65.9 → 65.9% hit), but real weather adds
  about 7 points (→ 72.7%; utility_profile part C). The error that's left is local weather the forecasts miss.
- **It isn't limited to 46 storms.** The network learns from weather, not outages. It can train on every forecast
  day of every tropical storm 2014–2025, including ones that never hit land, and even ordinary windy days. That's
  plenty of data for deep learning.

- **The most room is at long leads, where crews need it.** Gap between the honest model and the same model with the
  real path and real weather (utility_profile part C):

  | Lead | Hit rate: honest → perfect information | Error removed: honest → perfect information |
  |---|---|---|
  | 12 h per county | 65.9 → 72.7% (about 7 points) | 66.7 → 70.4% |
  | 36 h before landfall | 56.7 → 73.5% (about 17 points: path about 6, weather about 11) | 62.7 → 70.6% |

  Aim this idea at 36–72 h first. At those leads the real path also matters, so AI weather models' track forecasts
  (e.g. Google DeepMind's cyclone model) could help there too. Archived AI forecasts exist only for recent seasons,
  though; older storms would have to be rerun on a large GPU.

## Why it might not

- **It looks like ideas that failed before:**
  - Anthony's CNN over a 400 km gust map changed rank correlation by −0.001.
  - HRRR forecast gusts and fresher GEFS runs failed in short_lead.

  The difference is that those were trained on outage labels from 46 storms. This one is trained on weather.
- **The ceiling is low.** A 12 h forecast can only be corrected so far. Most of what is left may be unpredictable
  (gusts, local convection).

## How to test it

1. **Step 1, weather only:** does the corrected gust beat raw GEFS against held-out ASOS stations and HRRR analysis,
   storm-held-out? If not, stop.
2. **Step 2:** add the corrected gust to the 12 h headline model and score it with `evaluate()` and the pre-set rule,
   with a placebo (another storm's correction).

## Cost

- Weeks.
- Large downloads: GEFS and HRRR or ERA5 gust maps for many days. The HRRR download took hours for utility_profile.
- GPU training: the friend's RTX 4080.
- Keep Cole's laptop on AC power with the lid open during downloads; it sleeps otherwise, and downloads stalled twice
  before.
