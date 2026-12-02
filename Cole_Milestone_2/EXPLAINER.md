# Milestone 2 in plain English

This note explains what `writeup.tex` describes, in plain terms. Every number here comes from `results.csv` or the output of `pca_tiers.py`.

## 1. The question

When a hurricane is still offshore, can we predict which counties will lose power, and how badly? Utilities need to know days ahead, so they can move repair crews and equipment into place before the storm arrives.

## 2. What data went in

- **One row per county per storm** (a "county–storm pair"). For example, Lee County, Florida during Hurricane Ian is one pair. There are 10,567 pairs from 46 storms (2016–2025).
- **The answer we try to predict (the "label")** is the worst share of the county's customers without power during the storm, from the EAGLE-I outage dataset. It runs from 0 (nobody lost power) to 1 (everybody did). A pair is **severe** if at least 20% of customers lost power.
- **Forecast inputs.** The National Hurricane Center issues a new forecast (an "advisory") every six hours. From each one I compute 29 numbers for the county:
  - forecast wind at the county (from a standard wind model run on the forecast track);
  - NHC's probability of strong winds;
  - forecast rainfall and storm-surge probabilities;
  - 4 yes/no flags for missing pieces (for example, "inland county, so no surge").
- **County inputs (static, the same for every storm).** 34 numbers: population, substations, power lines, roads, tree cover, housing, income, utility reliability, elevation, and so on, plus 6 yes/no flags for missing values.
- **Lead time.** I make predictions 72, 48, 24 and 12 hours before the storm reaches the county. At 48 h, the model only sees advisories issued at least 48 hours before the wind arrives. That rule prevents the model from cheating with information from the future.
- **Train / validation / test split, by storm.**
  - Training: storms through 2020. The models learn from these.
  - Validation: the 2021 storms. I use these to make choices (when to stop training, which α to use).
  - Test: the 2022–2025 storms. They're only looked at at the end, to grade the models.

  A storm is never split across sets, so the test grades the models on storms they have never seen.
- **Standardizing.** I rescale each input so it has mean 0 and spread 1, using training data only. A missing value becomes 0, meaning "average", and its flag column records that it was missing.

## 3. The models

- **XGBoost (the baseline).** It builds hundreds of small decision trees, each one correcting the mistakes of the trees before it. It only sees the **latest** advisory plus the county inputs. It's the standard strong method for table-shaped data.
- **GRU (the main model).** A GRU is a neural network that reads a sequence one step at a time and keeps a running memory, like reading a sentence word by word. Here it reads the advisories in order, so it could notice that a forecast keeps shifting toward a county. Its memory (32 numbers) is combined with the county inputs and passed through a small network. The output goes through a squashing function so the prediction always lands between 0 and 1.
- **Last-advisory GRU (the ablation).** This is the same GRU, fed only the latest advisory. An *ablation* removes one ingredient to see whether it mattered. If this version does as well as the full GRU, the advisory history isn't helping.
- **Seeds.** A neural network's result depends a little on the random numbers it starts from (its "seed"). I trained each GRU with 3 seeds and report the average and the spread.
- **Early stopping.** The models train in rounds (an *epoch* is one pass over the training data). After each round I check the validation storms and keep the best version, which prevents memorizing the training storms. I tried two rules:
  - stop when the validation error stops improving;
  - stop when the validation ranking (Spearman ρ, below) stops improving, but train at least 50 epochs.

## 4. The loss function

The *loss* is the score the model tries to make small while it trains. Ordinary squared error treats guessing too low and too high the same way. My loss multiplies the error by **α when the model guesses too low**.

With α = 2, if a county really had 40% out:
- predicting 30% costs 2 × (0.1)² = 0.02;
- predicting 50% costs 1 × (0.1)² = 0.01.

So the model learns to lean high. The reason is that missing a severe outage (no crews sent, people on home medical equipment left unwarned) is worse than a false alarm.

I picked α on the validation storms. I took the α with the fewest missed severe counties, as long as the average error stayed within 25% of the plain (α = 1) model's. That gave α = 2. I also gave XGBoost this same loss, so the comparison is fair.

## 5. What the metrics mean

- **Spearman ρ (rank correlation, −1 to 1).** Does the model put the counties in the right order, worst-hit first? 1 is a perfect order. This matters because crews go where damage is expected to be worst.
- **MAE (mean absolute error).** On average, how far off is the predicted share of customers out? An MAE of 0.15 means 15 percentage points off on average.
- **AUC (0.5 to 1).** Pick one truly severe county and one non-severe county at random. AUC is the chance the model gives the severe one the higher score. 0.5 is a coin flip; 1 is perfect.
- **Miss rate.** Of the truly severe counties, the share the model predicted below 20%. In other words, the severe counties the system would have ignored. Lower is better.

## 6. What PCA did

PCA (principal component analysis) takes the 53 inputs per county at 48 h and finds the few directions along which counties differ most. I then name each direction by the inputs that drive it:
- **Direction 1 (22% of the variation): "how strong the forecast wind is."**
- **Direction 2 (14%): "how urban and built-up the county is."**

A second PCA on county inputs alone, with one row per county, finds the same "urban" direction first. Its second direction is "forested upland vs. low-lying wetland".

PCA never sees the outages or the model. It shows **how counties group**, not **why the model predicts what it does**.

## 7. What the results mean

- **The loss works.** With α = 2, every model misses fewer severe counties. At 48 h, XGBoost's miss rate falls from 0.483 to 0.374. The average error rises only a little (by 0.009–0.020). Most of that gain comes from the loss itself, not from the GRU.
- **The forecast history didn't help (yet).** The GRU fed only the latest advisory beat the GRU fed the full history at 48, 24 and 12 h. The one exception is 72 h.
- **The neural net itself is competitive.** The last-advisory GRU roughly ties XGBoost on ranking at 48–12 h. For example, at 12 h its ρ is 0.571 against 0.544 for XGBoost with α = 2. It also misses fewer severe counties, but XGBoost has a slightly higher AUC. With only 8–11 test storms, differences of 0.01–0.03 are within noise.
- **Helene matters a lot.** Hurricane Helene (2024) holds 255 of the 522 severe test pairs at 48 h. Removing it lowers every model's score, but the ranking of models stays the same.
- **Warning tiers work reasonably well.**
  - Watch means a prediction of at least 0.2; warning means at least 0.5.
  - Together the tiers flag 686 of 2,076 test pairs and catch 327 of the 522 severe ones (63%).
  - 67% of "warning" counties really were severe.
  - The tiers come from XGBoost with α = 2, chosen because it had the best validation AUC (0.837).
- **The main weakness** is that 2021, the validation year, was mild: only about 6% of its pairs were severe, against 24–27% in the test years. So "best on validation" may not mean "best on bad storms", and training tends to stop very early.

## 8. Five questions the professor might ask

1. **Why not just use the latest forecast?**
   That's exactly what I tested with the last-advisory GRU. So far the latest advisory is enough at 48–12 h. The history only helped at 72 h, where forecasts are least settled. The next step is to give the model the *changes* between advisories directly, instead of raw history.

2. **Isn't leaning high just inflating the predictions?**
   Partly, yes, on purpose. The cost is measured: average error rises by 0.009–0.020, while the miss rate drops by 6–13 points. Ranking ability (ρ, AUC) barely moves, by 0.016 at most. α was chosen on 2021 storms, never on the test storms.

3. **How do you know you aren't cheating with future information?**
   At each lead time the model only sees advisories issued that many hours before the wind reached the county. Storms are split by year, and every scaling and PCA step uses training data only. The county's arrival time comes from the after-the-fact storm track, but I only use it to decide which advisories are allowed, never as an input.

4. **Are 8–11 test storms enough to say one model is better?**
   Not for small differences. I treat gaps of 0.01–0.03 in ρ as ties. The Helene check shows the conclusions don't hinge on one storm. The next step is leave-one-storm-out testing, where each of the 46 storms takes a turn as the test storm.

5. **What does PCA add if it doesn't explain the model?**
   It describes the counties. Most variation is "how strong is the forecast wind" and "how urban is the county". It also shows that the model does more than read off the main wind axis: that axis alone separates severe counties with AUC 0.649, against 0.764 for the model.
