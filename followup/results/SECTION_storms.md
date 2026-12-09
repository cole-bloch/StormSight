# Every storm, one by one, and what separates comparable storms

All numbers come from the headline run: 46 storms, 10,567 storm-and-county cases, forecasts made about half a day
before landfall, each storm forecast by models trained on the other 45. Script: `followup/storms.py`.

## Pictures and maps of all 46 storms

- `figures/storm_grid_satellite.png`: the infrared satellite picture of every storm at the time its forecast was
  made, labelled with the landfall wind and the hours before landfall. These are the pictures the satellite network
  reads. They range from clear eyes (Michael 2018, Laura 2020, Ian 2022) to loose cloud clusters with no visible
  centre (Emily 2017, Imelda 2019, Danny 2021).
- `figures/storm_grid_maps_1.png` to `storm_grid_maps_4.png`: for every storm, the real outage map beside the
  StormSight forecast on one colour scale, with the real path (black) and the StormSight forecast path (blue).
  The blue line includes the satellite network's earlier readings, which is why it is jagged for a few weak
  storms (Colin 2022, Henri 2021, Emily 2017).
- `results/storm_summary.csv` and `storm_summary.md`: one row and one sentence per storm.

## What the per-storm table shows

- **StormSight has the lowest error of the three models on 26 storms, the NOAA-fed model on 17 and the weather-only
  model on 3.** Head to head, StormSight has lower error than the NOAA-fed model on 28 of 46 storms.
- **The outages are concentrated in a few storms.** 13 storms put more than a million customers out; together they
  hold 80% of all customers out. The five storms with the most counties above 20% hold half of all such counties.
- **StormSight finds the right places in the big storms.** In the 17 storms with 30 or more counties above 20%, 1,060
  of 1,483 such counties (71%) are in its top list. In the 19 storms with 1 to 12 such counties, only 28 of 125 (22%)
  are. The hit rate is therefore a statement about large events; isolated severe counties in weak storms are
  mostly missed.
- **Totals are forecast too low.** Summed over all storms StormSight forecasts 44.5 million customers out against
  56.6 million real (79%); the NOAA-fed model forecasts 40.9 million (72%). StormSight is below the real total in
  33 of 46 storms, and in 12 of the 13 storms above a million customers (median forecast 73% of the real total).
- **Largest misses.** Too low: Isaias 2020 (34% of the real total; the outages were in the dense Northeast, far up
  the path), Alberto 2018 (40%), Nicholas 2021 (43%), Imelda 2019 (44%), Beryl 2024 (47%; Houston). Too high:
  Nicole 2022 (3.0 times the real total) and Eta 2020 (1.6 times), both late-season Florida storms.
- **Where StormSight and the NOAA-fed model differ most.** StormSight is better by more than 2 customers per 100
  on Helene 2024, Matthew 2016 and Harvey 2017. The NOAA-fed model is better by more than 2 on Nicole 2022 and
  Francine 2024.
- **Ranking counties within a storm works in every storm.** The within-storm rank correlation between forecast and
  real outage has a median of 0.63 (range 0.24 to 0.87).

## Storms with comparable wind inputs and different outages

`figures/comparable_storms.png`, `results/comparable_storms.md` (top pairs), `comparable_storms.csv` (all 166 pairs),
`storm_level.csv` (the storm-level inputs and outcomes), `comparable_stats.csv`.

Each storm was described by five wind inputs known at forecast time: the satellite network's wind reading, the
peak wind on the forecast path, the gust forecast within 100 km of the path, the 90th-percentile gust forecast
over the storm's counties, and the customer-weighted chance of 58 mph wind. Two storms are called comparable when
these differ by at most half a standard deviation on average. That gives 166 of 1,035 pairs. The outcome is the
share of customers out within 100 km of the forecast path.

- **Comparable wind does not mean comparable outage.** 62 of the 166 comparable pairs differ by 5 points of outage
  or more. Examples: Beryl 2024 (62% out) against Nate 2017 (4%), Henri 2021 (7%) and Hermine 2016 (9%); Ida 2021
  (69%) and Laura 2020 (46%) against Harvey 2017 (5%); Matthew 2016 (66%) against Dorian 2019 (29%); Zeta 2020
  (36%) against Nate 2017 (4%).
- **StormSight usually names the worse storm but understates the gap.** It forecast the right storm as the worse
  one in 74% of those 62 pairs (67% of all comparable pairs). Its forecast gap was only about a quarter of the real
  gap (median 24%). Ida against Harvey is a pair it gets right (73% vs 9% forecast); Beryl is the storm it misses
  (28% forecast, 62% real).
- **No single other input explains the gaps.** Among comparable pairs with a gap of 2 points or more (88 pairs),
  the worse storm had wetter soil in 51%, more tree cover in 50%, more customers near the path in 56%, denser
  counties in 55%, a worse outage history in 58% and a higher forward speed in 41%. All are close to a coin flip.
  The only differences with any correlation to the size of the gap are outage history (+0.26) and month (−0.22,
  earlier in the season is worse). The gaps are specific to the storm and place (for example which city the core
  crossed), not to one measured factor.
- **Storm totals are forecast well in relative terms.** Across the 46 storms, the correlation between the forecast
  and real share of customers out is 0.93 (0.92 on the log scale, rank correlation 0.88). On the log scale
  StormSight explains 80% of the storm-to-storm variance, the NOAA-fed model 76%, the weather-only model 70%, and a
  straight-line fit on the five wind inputs alone 63% (each storm left out in turn).
- **How much storms differ beyond their inputs.** 16% of the variance of the outage (logit scale) lies between
  storms and 84% between counties within a storm. After StormSight's forecast is subtracted, 7% of the remaining
  error variance still lies between storms (8% for the weather-only model, 6% for the NOAA-fed model). So about
  one fourteenth of what the model misses is a whole-storm effect that no county-level input captured; the rest is
  county-to-county error within storms.

## Caveats

- These are 46 storms; the pair comparisons reuse the same storms many times (Beryl appears in five of the top
  seven pairs), so they are illustrations, not independent tests.
- "Comparable" depends on the five inputs and the half-standard-deviation cut-off chosen here. Storm size and
  where the core meets dense counties are not in the five numbers.
- Harvey 2017 shows only 5% of customers out near the path at 132 mph. Its damage was mostly flooding, and outage
  reporting for Texas in 2017 may be incomplete; pairs that include Harvey should be read with that in mind.
- The "top list" behind the caught counts is pooled over all storms (1,739 cases, the number truly above 20%), the
  same list as the hit rate. Within a weak storm a county can be ranked first and still not make the pooled list.
- Customers out is the forecast share times the county's customer count, summed. Peaks in different counties need
  not happen at the same hour, so these sums are larger than a storm's simultaneous peak.
- The per-storm sentences are generated from the table, with no outside facts.
