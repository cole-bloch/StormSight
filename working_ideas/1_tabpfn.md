# Idea 1: TabPFN, a pretrained transformer for small tables

## What it is

- TabPFN (Hollmann et al., *Nature* 2025; newer releases from Prior Labs) is a transformer pretrained on millions of
  synthetic tables.
- It doesn't train on our data the usual way. It reads the training rows as context and predicts the new rows in one
  pass.
- It was built for small tables (up to about 10,000 rows in v2; later versions claim more). Ours has 10,567 rows and
  56 inputs.
- For regression it returns a full predictive distribution, so it gives ranges as well as a point forecast.
- It is real deep learning, and the reason it can work where our from-scratch networks didn't is that it arrives
  pretrained.

## Why it might work

- On small tables it often matches or beats tuned XGBoost.
- Its mistakes will differ from the trees' mistakes. Anthony's average of four models already gained +1.7 error
  removed (range +0.1 to +3.3), so adding a network to an average is a likely gain even if TabPFN alone only ties.

## How to test it (same harness as the headline)

1. **Model:** `TabPFNRegressor` in place of XGBoost inside `model_fixes/common.py` `xfold`. Keep the same inputs
   (`features(per_county=True)` + the 5 track inputs) and the same target, log10(y + 0.001).
   - Training rows: the 45 other storms. Prediction: the held-out storm.
   - With 200 simulated tracks the prediction set is about 250 counties × 200 = 50,000 rows per storm. If that is too
     slow, use 20 tracks and check, on XGBoost, that 20 vs 200 tracks changes almost nothing.
   - If there are too many training rows for the version used, subsample to the limit (fixed seed) and say so.
2. **Score:** `evaluate()` at B 12 h against the headline: density-weighted hit, error removed, and the storm
   bootstrap. Use several seeds, because the hit rate moves 2–3 points with the seed alone.
3. **Averages:** headline + TabPFN, and Anthony's four-model average + TabPFN.
4. **Ranges:** check whether its 80% ranges cover severe counties better than fix 6's 49–64%.
5. **Rule:** set the keep rule before running (error-removed range above 0; hit not down more than 1 point).

## Cost

- Slow on Cole's M3: no CUDA, and 8 GB of memory is shared with everything else.
- Run it on the friend's RTX 4080: 46 folds of in-context prediction should take minutes to an hour there. Measure
  one fold first.
- Install `tabpfn` in a separate environment so the project `.venv` stays unchanged.
- Check the licence of the version used (fine for coursework).
