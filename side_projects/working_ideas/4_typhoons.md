# Idea 4: typhoons and other extra storms

Assessed 2026-12-06. Verdict:
- **Unlikely to improve the US model.**
- **Possible, but costly, as a replication abroad.**

## Would typhoon storms make the US model more accurate? Probably not

1. **No uniform outage data.** There is no typhoon equivalent of EAGLE-I.
   - **Taiwan:** a public competition dataset has 8 typhoons (2014–2016) with outages per village, plus 2 test
     typhoons (GitHub `Tang-Li-Jen/Power-outage-prediction-competition`).
   - **Japan:** utility outage records (e.g. TEPCO for Faxai 2019) were lent to researchers. No public
     municipality-level archive was found.
   - **Philippines, China:** nothing public was found.
2. **Most of our inputs are US-only:**
   - census and social-vulnerability data
   - utility reliability (SAIDI/SAIFI) and utility mix
   - EAGLE-I outage history
   - NHC wind probabilities

   Typhoon rows would lack most of the model's inputs.
3. **Even more US hurricanes would help only a little.** The learning curve (10/20/30/40/45 storms →
   63.0/64.3/64.6/65.3/65.6% error removed) gains about 1 point per doubling. Doubling to about 92 US storms would add
   about +1. Out-of-region storms would add less or hurt, as blizzards and other storm types did before.
4. **Different grids and units.** Building codes and how much of the grid is underground differ. Japan and Taiwan count
   households; EAGLE-I counts customers.

## US islands, checked locally

- **Guam:** not in EAGLE-I.
- **Puerto Rico:** in EAGLE-I only from 2022, and only as 6–7 coarse areas, not its 78 municipios. Fiona 2022 shows a
  peak of 1,079,867 customers out on 2022-09-19. That's too coarse for county-level training.

## As a replication ("does our method work elsewhere?")

- The Taiwan dataset is the realistic option. Each of its typhoons would need:
  - forecast tracks and intensities (JTWC or Taiwan's weather agency)
  - GEFS gusts (global, so available)
  - village data from Taiwan's open data
- Then run the same storm-held-out scoring and lead-time curve.
- **Value:** a transferability section for a journal paper. It wouldn't improve the US numbers.
- **Cost:** 1–2 weeks of new data pipeline for 10 storms. Not worth it for the class report.

## Cheaper in-region option, if more storms are ever wanted

- **2015 US landfalls:** EAGLE-I starts Nov 2014, so no 2014 storm is covered. 2015 had only weak landfalls
  (e.g. tropical storms Ana and Bill), and early utility coverage is lower. Check `coverage_history.csv` first.
