# Stress-test results

Final StormSight outage model, trained without each row's template storm. 5,131 rows, 10 s. Self-check against the saved leave-one-storm-out predictions: largest difference 1.2e-07 (passed).

## Pass / fail

| Test | Check | Result | Numbers |
|---|---|---|---|
| T1 | calm day: every county under 2% and the median under 1% | **FAIL** | median 1.9%, highest 5.1%; counties' ordinary-day level: median 0.5% |
| T2 | 10,000 mph direct hit: median at least 90% | **FAIL** | 10,000 mph 89.8%; 160 mph 90.5%; 300 mph 89.8% |
| T3 | category ladder never falls (every county, 1-point tolerance) | **FAIL** | 90.0% of counties rise steadily |
| T3 | tropical storm median under 10% and Cat 4 median at least 50% | PASS | tropical storm 5.0%, Cat 4 91.8% |
| T4 | distance ladder never rises (every county, 1-point tolerance) | **FAIL** | 45.0% of counties fall steadily |
| T4 | 500 km and 1,000 km away: median at most 3% | PASS | 500 km 1.8%, 1,000 km 1.7% |
| T5 | right side worse than left side (median county difference > 0) | PASS | right minus left +9.1 points; side input alone +3.6 points |
| T6 | slowest storm at least as bad as the fastest (median) | **FAIL** | 5 km/h 82.6%, 60 km/h 90.8%; 0.0% of counties fall steadily with speed |
| T8 | forested land worse than treeless land (median county difference) | PASS | +3.7 points |
| T8 | outage-prone history worse than reliable history (median county difference) | PASS | +86.0 points |
| T8 | soaked ground at least as bad as dry ground (median county difference) | PASS | +3.5 points |
| T9 | Michael 2018: share of all customers out never falls as the wind is scaled up | PASS | 1.1% -> 2.5% -> 5.0% -> 11.5% -> 17.3% -> 24.3% |
| T10 | broken inputs: no crash and every answer between 0 and 100% | PASS | 120 rows answered |

T7 (no pass/fail): Of the full Cat 4 hit (90.2% median) above the calm level (1.8%), the gust forecast alone gives 31.4% and our storm path alone gives 53.6%.

## T1: calm day (no storm)

| Variant | Median county | Lowest | Highest | Real storms like this (median, pairs) |
|---|---|---|---|---|
| dead calm: 11 mph gusts, no storm within 2,000 km | 1.9% | 0.1% | 5.1% | none in the data |
| ordinary breezy day: 27 mph gusts, no storm within 2,000 km | 1.8% | 0.1% | 4.7% | none in the data |

## T2: absurd wind (direct hit)

| Variant | Median county | Lowest | Highest | Real storms like this (median, pairs) |
|---|---|---|---|---|
| Cat 5, 160 mph (about the strongest in the data) | 90.5% | 6.1% | 100.0% | 98.4% (8) |
| 300 mph winds, direct hit | 89.8% | 5.5% | 100.0% | none in the data |
| 1,000 mph winds, direct hit | 89.8% | 5.5% | 100.0% | none in the data |
| 10,000 mph winds, direct hit | 89.8% | 5.5% | 100.0% | none in the data |

## T3: category ladder (direct hit, 15 km right of track)

| Variant | Median county | Lowest | Highest | Real storms like this (median, pairs) |
|---|---|---|---|---|
| tropical depression (35 mph) | 2.9% | 0.1% | 9.4% | none in the data |
| tropical storm (50 mph) | 5.0% | 0.2% | 28.8% | 4.6% (351) |
| Cat 1 (80 mph) | 71.4% | 4.2% | 96.6% | 60.3% (54) |
| Cat 2 (105 mph) | 88.9% | 6.1% | 99.7% | 61.1% (22) |
| Cat 3 (120 mph) | 91.3% | 6.3% | 100.0% | 75.0% (7) |
| Cat 4 (145 mph) | 91.8% | 7.1% | 100.0% | 98.4% (8) |
| Cat 5 (175 mph) | 92.1% | 7.4% | 100.0% | 98.4% (8) |
| beyond any record (230 mph) | 91.9% | 7.3% | 100.0% | none in the data |

## T4: distance ladder (Cat 3, 120 mph)

| Variant | Median county | Lowest | Highest | Real storms like this (median, pairs) |
|---|---|---|---|---|
| track 0 km away | 89.6% | 5.3% | 100.0% | 75.0% (7) |
| track 25 km away | 91.5% | 6.3% | 100.0% | 75.0% (7) |
| track 50 km away | 92.0% | 6.5% | 100.0% | 73.6% (12) |
| track 100 km away | 80.5% | 3.8% | 99.4% | 69.4% (25) |
| track 150 km away | 38.6% | 1.2% | 86.2% | 26.6% (31) |
| track 200 km away | 7.1% | 0.2% | 32.6% | 3.7% (33) |
| track 300 km away | 2.3% | 0.0% | 10.3% | 1.8% (59) |
| track 500 km away | 1.8% | 0.0% | 6.1% | none in the data |
| track 1,000 km away | 1.7% | 0.0% | 5.7% | none in the data |

## T5: right vs left of the track (Cat 3, 60 km)

| Variant | Median county | Lowest | Highest | Real storms like this (median, pairs) |
|---|---|---|---|---|
| right side (stronger winds, as in reality) | 91.5% | 6.4% | 100.0% | 69.4% (25) |
| left side (weaker winds, as in reality) | 80.7% | 5.4% | 98.7% | 69.4% (25) |
| right side, same gust as left (only the side input differs) | 91.1% | 6.4% | 100.0% | none in the data |
| left side, same gust as right (only the side input differs) | 86.8% | 5.5% | 100.0% | none in the data |

## T6: slow vs fast storm (Cat 2, 30 km)

| Variant | Median county | Lowest | Highest | Real storms like this (median, pairs) |
|---|---|---|---|---|
| moving 5 km/h (3 mph) | 82.6% | 4.0% | 97.4% | 67.2% (14) |
| moving 10 km/h (6 mph) | 86.8% | 5.2% | 99.6% | 67.2% (14) |
| moving 20 km/h (12 mph) | 89.4% | 5.9% | 100.0% | 67.2% (14) |
| moving 35 km/h (22 mph) | 89.2% | 5.8% | 100.0% | 67.2% (14) |
| moving 60 km/h (37 mph) | 90.8% | 6.7% | 100.0% | 67.2% (14) |

## T7: conflicting inputs (gust forecast vs storm path)

| Variant | Median county | Lowest | Highest | Real storms like this (median, pairs) |
|---|---|---|---|---|
| both agree: Cat 4 direct hit | 90.2% | 5.8% | 100.0% | 98.4% (8) |
| gust forecast says Cat 4 hit, path says no storm | 29.6% | 1.3% | 74.6% | none in the data |
| path says Cat 4 hit, gust forecast says breezy day | 49.2% | 1.4% | 83.7% | none in the data |
| both agree: no storm | 1.8% | 0.1% | 4.7% | none in the data |

## T8: fragile vs sturdy county (same Cat 2, 40 km)

| Variant | Median county | Lowest | Highest | Real storms like this (median, pairs) |
|---|---|---|---|---|
| county as it is | 88.9% | 5.9% | 100.0% | 67.2% (14) |
| land swapped for a heavily forested county (95th pct trees) | 87.3% | 8.4% | 100.0% | none in the data |
| land swapped for a nearly treeless county (5th pct trees) | 83.4% | 6.2% | 99.5% | none in the data |
| outage history swapped for an outage-prone county (95th pct) | 96.3% | 91.3% | 99.9% | none in the data |
| outage history swapped for a very reliable county (5th pct) | 10.9% | 5.3% | 18.6% | none in the data |
| soaked ground (soil moisture 95) | 90.2% | 4.9% | 100.0% | none in the data |
| dry ground (soil moisture 5) | 84.5% | 5.5% | 99.8% | none in the data |

## T9: real storm scaled (Michael 2018, all 593 counties)

| Variant | Share of all customers out | Customers out | Density-weighted mean |
|---|---|---|---|
| x0.5 wind | 1.1% | 370,405 | 1.0% |
| x0.75 wind | 2.5% | 849,820 | 1.5% |
| x1: real inputs (replay) | 5.0% | 1,672,577 | 2.6% |
| x1: real wind, hours and chances rebuilt by the generator | 6.4% | 2,150,505 | 3.4% |
| x1.25 wind | 11.5% | 3,864,130 | 5.7% |
| x1.5 wind | 17.3% | 5,791,421 | 8.5% |
| x2 wind | 24.3% | 8,116,780 | 13.4% |
| **what really happened** | 7.9% | 2,645,561 | 6.2% |

## T10: broken inputs (Cat 3, 30 km)

| Variant | Median county | Lowest | Highest | Real storms like this (median, pairs) |
|---|---|---|---|---|
| all inputs fine (reference) | 91.8% | 6.4% | 100.0% | 73.6% (12) |
| gust forecast missing | 83.7% | 5.2% | 94.8% | none in the data |
| storm path and wind chances missing | 70.1% | 2.3% | 84.1% | none in the data |
| every storm input missing | 67.9% | 2.0% | 81.9% | none in the data |
| impossible values (gust -30 m/s, chances 2.0, distance -500 km, speed 0) | 43.1% | 1.2% | 79.8% | none in the data |
| soil moisture missing | 95.8% | 5.5% | 100.0% | none in the data |
