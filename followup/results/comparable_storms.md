# Storms with comparable wind inputs and different outages

Each storm is described by five wind inputs known at the forecast time: wind_now_kt, path_peak_wind_kt, gust_near, gust_p90, p50_c (the satellite network's wind reading now, the peak wind on the forecast path, the gust forecast within 100 km of the path, the 90th-percentile gust forecast over the storm's counties, and the customer-weighted chance of 58 mph wind). Two storms are "comparable" when these differ by at most 0.5 standard deviations on average: 166 of 1035 pairs.
Outage = customers out as a share of customers in counties within 100 km of the forecast path.

| More outage | Less outage | Wind distance (sd) | Actual outage (%) | StormSight forecast (%) | Gust near path (m/s) | Soil moisture | Tree cover | Forward speed (km/h) | Customers near path (M) |
|---|---|---|---|---|---|---|---|---|---|
| Ida 2021 | Harvey 2017 | 0.47 | 69.5 vs 4.9 | 73.4 vs 9.5 | 33 vs 38 | 55 vs 47 | 0.58 vs 0.45 | 15 vs 6 | 1.63 vs 0.52 |
| Beryl 2024 | Nate 2017 | 0.42 | 61.8 vs 4.3 | 27.9 vs 7.5 | 28 vs 25 | 47 vs 32 | 0.41 vs 0.64 | 22 vs 32 | 4.12 vs 1.45 |
| Beryl 2024 | Henri 2021 | 0.38 | 61.8 vs 7.2 | 27.9 vs 8.2 | 28 vs 24 | 47 vs 56 | 0.41 vs 0.57 | 22 vs 18 | 4.12 vs 1.74 |
| Beryl 2024 | Nicole 2022 | 0.43 | 61.8 vs 7.2 | 27.9 vs 24.7 | 28 vs 28 | 47 vs 44 | 0.41 vs 0.47 | 22 vs 35 | 4.12 vs 5.49 |
| Beryl 2024 | Hermine 2016 | 0.33 | 61.8 vs 8.6 | 27.9 vs 10.5 | 28 vs 24 | 47 vs 58 | 0.41 vs 0.60 | 22 vs 35 | 4.12 vs 3.39 |
| Laura 2020 | Harvey 2017 | 0.39 | 45.8 vs 4.9 | 54.1 vs 9.5 | 32 vs 38 | 48 vs 47 | 0.55 vs 0.45 | 30 vs 6 | 0.94 vs 0.52 |
| Beryl 2024 | Isaias 2020 | 0.26 | 61.8 vs 22.8 | 27.9 vs 6.9 | 28 vs 25 | 47 vs 52 | 0.41 vs 0.59 | 22 vs 54 | 4.12 vs 20.10 |
| Matthew 2016 | Dorian 2019 | 0.45 | 66.4 vs 29.1 | 38.6 vs 33.1 | 33 vs 27 | 88 vs 68 | 0.63 vs 0.66 | 19 vs 26 | 2.48 vs 0.73 |
| Zeta 2020 | Nate 2017 | 0.39 | 36.3 vs 4.3 | 27.5 vs 7.5 | 25 vs 25 | 66 vs 32 | 0.62 vs 0.64 | 67 vs 32 | 2.29 vs 1.45 |
| Matthew 2016 | Helene 2024 | 0.37 | 66.4 vs 38.1 | 38.6 vs 28.4 | 33 vs 29 | 88 vs 77 | 0.63 vs 0.61 | 19 vs 39 | 2.48 vs 5.88 |
| Zeta 2020 | Hermine 2016 | 0.44 | 36.3 vs 8.6 | 27.5 vs 10.5 | 25 vs 24 | 66 vs 58 | 0.62 vs 0.60 | 67 vs 35 | 2.29 vs 3.39 |
| Ida 2021 | Florence 2018 | 0.49 | 69.5 vs 44.1 | 73.4 vs 24.3 | 33 vs 27 | 55 vs 44 | 0.58 vs 0.72 | 15 vs 7 | 1.63 vs 1.12 |
| Ida 2021 | Laura 2020 | 0.49 | 69.5 vs 45.8 | 73.4 vs 54.1 | 33 vs 32 | 55 vs 48 | 0.58 vs 0.55 | 15 vs 30 | 1.63 vs 0.94 |
| Sally 2020 | Idalia 2023 | 0.36 | 44.4 vs 20.8 | 27.7 vs 14.8 | 25 vs 21 | 56 vs 46 | 0.69 vs 0.65 | 12 vs 30 | 1.32 vs 2.99 |
| Matthew 2016 | Florence 2018 | 0.45 | 66.4 vs 44.1 | 38.6 vs 24.3 | 33 vs 27 | 88 vs 44 | 0.63 vs 0.72 | 19 vs 7 | 2.48 vs 1.12 |

## What the numbers say

- Among the 166 comparable pairs, 62 differ by 5 points of outage or more. StormSight forecast the right storm as the worse one in 74% of those (67% of all comparable pairs), and its forecast gap was 24% of the real gap (median).
- Other inputs of the storm with more outage, among comparable pairs with a gap of 2 points or more (88 pairs): higher soil moisture in 51% (correlation of the difference with the outage gap +0.05); higher tree cover in 50% (correlation of the difference with the outage gap -0.13); higher forward speed (km/h) in 41% (correlation of the difference with the outage gap +0.06); higher customers within 100 km of the path (M) in 56% (correlation of the difference with the outage gap +0.01); higher log population density in 55% (correlation of the difference with the outage gap +0.10); higher outage history in 58% (correlation of the difference with the outage gap +0.26); higher month in 40% (correlation of the difference with the outage gap -0.22).
- Storm totals: correlation between StormSight's forecast and the actual share of customers out is 0.93 (0.92 on the log scale, rank correlation 0.88). On the log scale StormSight explains 80% of the storm-to-storm variance, the NOAA-fed model 76%, the weather-only model 70%, and a straight-line fit on the five wind inputs alone 63% (leave-one-storm-out; 73% in sample).
- Share of the variance between storms (logit scale): 16% of the outage itself, 8% of the weather-only model's error, 6% of the NOAA-fed model's error and 7% of StormSight's error. On the raw share scale: 16%, 7%, 7% and 7%.
- StormSight's storm total is below the actual total in 33 of 46 storms (median forecast / actual = 0.85).
