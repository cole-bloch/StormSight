# Every storm: what happened and what StormSight forecast

Forecasts made about half a day before landfall, each by models trained on the other 45 storms. Error = density-weighted mean absolute error in customers per 100. "Caught" = counties above 20% that are in StormSight's pooled top list (the list behind the hit rate).

| Storm | Landfall | Wind (mph) | Counties | Customers out: true / StormSight / NOAA-fed | Over 20%: true / caught | Error: StormSight / NOAA-fed / weather | Rank corr. | Best |
|---|---|---|---|---|---|---|---|---|
| Colin 2016 | 2016-06-07 | 52 | 266 | 188 k / 161 k / 204 k | 5 / 0 | 1.3 / 1.6 / 1.8 | 0.51 | StormSight |
| Hermine 2016 | 2016-09-02 | 81 | 418 | 878 k / 946 k / 790 k | 37 / 23 | 1.4 / 1.3 / 2.2 | 0.74 | NOAA-fed |
| Matthew 2016 | 2016-10-08 | 86 | 228 | 3.43 M / 1.81 M / 1.48 M | 103 / 71 | 16.2 / 18.4 / 16.7 | 0.84 | StormSight |
| Cindy 2017 | 2017-06-22 | 52 | 148 | 91 k / 77 k / 87 k | 4 / 0 | 1.5 / 1.6 / 1.5 | 0.71 | StormSight |
| Emily 2017 | 2017-07-31 | 58 | 55 | 113 k / 147 k / 89 k | 0 / 0 | 0.9 / 0.8 / 0.9 | 0.30 | NOAA-fed |
| Harvey 2017 | 2017-08-26 | 132 | 189 | 265 k / 228 k / 637 k | 18 / 4 | 3.8 / 6.0 / 3.8 | 0.68 | StormSight |
| Irma 2017 | 2017-09-10 | 132 | 250 | 8.36 M / 6.66 M / 5.80 M | 162 / 134 | 21.5 / 22.6 / 23.4 | 0.87 | StormSight |
| Nate 2017 | 2017-10-08 | 86 | 172 | 139 k / 173 k / 294 k | 6 / 1 | 2.7 / 4.0 / 3.0 | 0.54 | StormSight |
| Alberto 2018 | 2018-05-28 | 46 | 98 | 102 k / 41 k / 43 k | 7 / 1 | 3.0 / 3.1 / 3.1 | 0.58 | StormSight |
| Gordon 2018 | 2018-09-03 | 52 | 158 | 203 k / 223 k / 165 k | 4 / 2 | 1.4 / 1.5 / 1.4 | 0.54 | Weather only |
| Florence 2018 | 2018-09-14 | 92 | 256 | 1.03 M / 742 k / 842 k | 36 / 30 | 4.6 / 5.0 / 5.8 | 0.72 | StormSight |
| Michael 2018 | 2018-10-10 | 161 | 593 | 2.65 M / 1.62 M / 1.73 M | 176 / 89 | 4.8 / 5.0 / 5.0 | 0.77 | StormSight |
| Barry 2019 | 2019-07-13 | 75 | 177 | 350 k / 255 k / 187 k | 22 / 11 | 3.1 / 3.4 / 4.5 | 0.74 | StormSight |
| Dorian 2019 | 2019-09-06 | 98 | 140 | 718 k / 546 k / 492 k | 35 / 20 | 5.4 / 4.5 / 5.4 | 0.75 | NOAA-fed |
| Imelda 2019 | 2019-09-17 | 46 | 67 | 119 k / 53 k / 43 k | 4 / 0 | 2.1 / 2.3 / 2.3 | 0.60 | StormSight |
| Bertha 2020 | 2020-05-27 | 52 | 100 | 103 k / 68 k / 60 k | 0 / 0 | 1.8 / 1.7 / 1.8 | 0.36 | NOAA-fed |
| Cristobal 2020 | 2020-06-07 | 52 | 224 | 251 k / 153 k / 183 k | 11 / 1 | 2.0 / 2.1 / 2.3 | 0.58 | StormSight |
| Fay 2020 | 2020-07-10 | 52 | 217 | 286 k / 240 k / 262 k | 0 / 0 | 0.6 / 0.6 / 1.0 | 0.36 | NOAA-fed |
| Hanna 2020 | 2020-07-25 | 92 | 41 | 290 k / 326 k / 235 k | 10 / 8 | 8.2 / 8.5 / 8.9 | 0.67 | StormSight |
| Isaias 2020 | 2020-08-04 | 92 | 524 | 5.54 M / 1.87 M / 1.84 M | 129 / 63 | 7.7 / 7.2 / 8.0 | 0.72 | NOAA-fed |
| Laura 2020 | 2020-08-27 | 150 | 253 | 1.10 M / 1.04 M / 1.24 M | 70 / 61 | 6.7 / 7.5 / 6.8 | 0.77 | StormSight |
| Sally 2020 | 2020-09-16 | 109 | 166 | 708 k / 500 k / 361 k | 22 / 14 | 5.6 / 6.4 / 7.9 | 0.65 | StormSight |
| Beta 2020 | 2020-09-22 | 52 | 80 | 64 k / 75 k / 86 k | 0 / 0 | 0.9 / 1.0 / 1.0 | 0.47 | StormSight |
| Delta 2020 | 2020-10-09 | 98 | 205 | 915 k / 847 k / 830 k | 63 / 53 | 5.5 / 4.6 / 7.1 | 0.84 | NOAA-fed |
| Zeta 2020 | 2020-10-28 | 115 | 848 | 3.77 M / 3.60 M / 3.08 M | 140 / 107 | 3.8 / 3.8 / 4.2 | 0.72 | StormSight |
| Eta 2020 | 2020-11-09 | 63 | 203 | 319 k / 500 k / 411 k | 8 / 0 | 2.7 / 2.3 / 2.7 | 0.46 | NOAA-fed |
| Claudette 2021 | 2021-06-19 | 46 | 347 | 276 k / 260 k / 224 k | 12 / 0 | 1.8 / 1.7 / 1.8 | 0.48 | NOAA-fed |
| Danny 2021 | 2021-06-28 | 40 | 112 | 47 k / 46 k / 49 k | 1 / 0 | 1.1 / 1.2 / 1.1 | 0.24 | StormSight |
| Elsa 2021 | 2021-07-07 | 63 | 676 | 1.25 M / 661 k / 799 k | 26 / 1 | 1.2 / 1.3 / 1.2 | 0.44 | Weather only |
| Fred 2021 | 2021-08-16 | 63 | 180 | 180 k / 122 k / 103 k | 9 / 3 | 1.6 / 1.6 / 1.6 | 0.57 | NOAA-fed |
| Henri 2021 | 2021-08-22 | 63 | 92 | 268 k / 330 k / 472 k | 1 / 1 | 0.6 / 0.7 / 0.6 | 0.61 | StormSight |
| Ida 2021 | 2021-08-29 | 150 | 389 | 1.95 M / 1.72 M / 1.82 M | 53 / 47 | 1.4 / 1.4 / 1.8 | 0.64 | StormSight |
| Mindy 2021 | 2021-09-09 | 58 | 151 | 128 k / 83 k / 72 k | 10 / 0 | 1.6 / 1.6 / 1.6 | 0.49 | NOAA-fed |
| Nicholas 2021 | 2021-09-14 | 75 | 98 | 539 k / 231 k / 162 k | 10 / 6 | 6.4 / 6.9 / 7.0 | 0.57 | StormSight |
| Colin 2022 | 2022-07-01 | 40 | 151 | 212 k / 102 k / 187 k | 5 / 0 | 2.2 / 2.4 / 2.3 | 0.38 | StormSight |
| Ian 2022 | 2022-09-28 | 127 | 201 | 3.93 M / 4.37 M / 3.12 M | 59 / 24 | 13.2 / 14.1 / 16.7 | 0.39 | StormSight |
| Nicole 2022 | 2022-11-10 | 75 | 146 | 561 k / 1.66 M / 1.23 M | 7 / 5 | 12.2 / 9.5 / 17.4 | 0.73 | NOAA-fed |
| Harold 2023 | 2023-08-22 | 58 | 46 | 73 k / 41 k / 41 k | 7 / 0 | 2.6 / 2.6 / 2.6 | 0.61 | Weather only |
| Idalia 2023 | 2023-08-30 | 115 | 292 | 954 k / 817 k / 700 k | 59 / 43 | 3.4 / 3.1 / 4.6 | 0.74 | NOAA-fed |
| Ophelia 2023 | 2023-09-23 | 69 | 203 | 236 k / 263 k / 264 k | 17 / 10 | 2.6 / 2.7 / 4.0 | 0.70 | StormSight |
| Beryl 2024 | 2024-07-08 | 92 | 130 | 2.90 M / 1.36 M / 1.55 M | 41 / 32 | 12.4 / 11.3 / 12.2 | 0.82 | NOAA-fed |
| Debby 2024 | 2024-08-05 | 81 | 326 | 976 k / 513 k / 615 k | 34 / 17 | 3.7 / 3.7 / 3.9 | 0.60 | NOAA-fed |
| Francine 2024 | 2024-09-11 | 104 | 115 | 527 k / 716 k / 520 k | 26 / 23 | 8.1 / 5.6 / 7.9 | 0.84 | NOAA-fed |
| Helene 2024 | 2024-09-27 | 138 | 664 | 5.88 M / 5.41 M / 4.58 M | 255 / 219 | 9.8 / 12.1 / 11.4 | 0.86 | StormSight |
| Milton 2024 | 2024-10-10 | 115 | 50 | 3.60 M / 2.61 M / 2.70 M | 31 / 27 | 13.7 / 15.0 / 21.5 | 0.84 | StormSight |
| Chantal 2025 | 2025-07-06 | 52 | 122 | 176 k / 233 k / 179 k | 4 / 0 | 2.4 / 2.1 / 2.9 | 0.37 | NOAA-fed |

## One sentence per storm

- **Colin 2016.** A moderate outage: 188,000 customers out across 266 counties at 52 mph landfall wind. StormSight forecast 161,000, within 14% of the total. Of 5 counties above 20%, 0 were in its top list. Error 1.3 per 100 against 1.6 for the NOAA-fed model (StormSight better).
- **Hermine 2016.** A large outage: 878,000 customers out across 418 counties at 81 mph landfall wind. StormSight forecast 946,000, within 8% of the total. Of 37 counties above 20%, 23 were in its top list. Error 1.4 per 100 against 1.3 for the NOAA-fed model (NOAA-fed better).
- **Matthew 2016.** A very large outage: 3.43 million customers out across 228 counties at 86 mph landfall wind. StormSight forecast 1.81 million, too low by 47%. Of 103 counties above 20%, 71 were in its top list. Error 16.2 per 100 against 18.4 for the NOAA-fed model (StormSight better).
- **Cindy 2017.** A moderate outage: 91,000 customers out across 148 counties at 52 mph landfall wind. StormSight forecast 77,000, within 15% of the total. Of 4 counties above 20%, 0 were in its top list. Error 1.5 per 100 against 1.6 for the NOAA-fed model (StormSight better).
- **Emily 2017.** A moderate outage: 113,000 customers out across 55 counties at 58 mph landfall wind. StormSight forecast 147,000, within 31% of the total. No county passed 20% and none was flagged. Error 0.9 per 100 against 0.8 for the NOAA-fed model (NOAA-fed better).
- **Harvey 2017.** A large outage: 265,000 customers out across 189 counties at 132 mph landfall wind. StormSight forecast 228,000, within 14% of the total. Of 18 counties above 20%, 4 were in its top list. Error 3.8 per 100 against 6.0 for the NOAA-fed model (StormSight better).
- **Irma 2017.** A very large outage: 8.36 million customers out across 250 counties at 132 mph landfall wind. StormSight forecast 6.66 million, within 20% of the total. Of 162 counties above 20%, 134 were in its top list. Error 21.5 per 100 against 22.6 for the NOAA-fed model (StormSight better).
- **Nate 2017.** A moderate outage: 139,000 customers out across 172 counties at 86 mph landfall wind. StormSight forecast 173,000, within 24% of the total. Of 6 counties above 20%, 1 was in its top list. Error 2.7 per 100 against 4.0 for the NOAA-fed model (StormSight better).
- **Alberto 2018.** A moderate outage: 102,000 customers out across 98 counties at 46 mph landfall wind. StormSight forecast 41,000, too low by 60%. Of 7 counties above 20%, 1 was in its top list. Error 3.0 per 100 against 3.1 for the NOAA-fed model (StormSight better).
- **Gordon 2018.** A moderate outage: 203,000 customers out across 158 counties at 52 mph landfall wind. StormSight forecast 223,000, within 10% of the total. Of 4 counties above 20%, 2 were in its top list. Error 1.4 per 100 against 1.5 for the NOAA-fed model (StormSight better).
- **Florence 2018.** A very large outage: 1.03 million customers out across 256 counties at 92 mph landfall wind. StormSight forecast 742,000, within 28% of the total. Of 36 counties above 20%, 30 were in its top list. Error 4.6 per 100 against 5.0 for the NOAA-fed model (StormSight better).
- **Michael 2018.** A very large outage: 2.65 million customers out across 593 counties at 161 mph landfall wind. StormSight forecast 1.62 million, too low by 39%. Of 176 counties above 20%, 89 were in its top list. Error 4.8 per 100 against 5.0 for the NOAA-fed model (StormSight better).
- **Barry 2019.** A large outage: 350,000 customers out across 177 counties at 75 mph landfall wind. StormSight forecast 255,000, within 27% of the total. Of 22 counties above 20%, 11 were in its top list. Error 3.1 per 100 against 3.4 for the NOAA-fed model (StormSight better).
- **Dorian 2019.** A large outage: 718,000 customers out across 140 counties at 98 mph landfall wind. StormSight forecast 546,000, within 24% of the total. Of 35 counties above 20%, 20 were in its top list. Error 5.4 per 100 against 4.5 for the NOAA-fed model (NOAA-fed better).
- **Imelda 2019.** A moderate outage: 119,000 customers out across 67 counties at 46 mph landfall wind. StormSight forecast 53,000, too low by 56%. Of 4 counties above 20%, 0 were in its top list. Error 2.1 per 100 against 2.3 for the NOAA-fed model (StormSight better).
- **Bertha 2020.** A moderate outage: 103,000 customers out across 100 counties at 52 mph landfall wind. StormSight forecast 68,000, too low by 34%. No county passed 20%, but 1 were in its top list (false alarms). Error 1.8 per 100 against 1.7 for the NOAA-fed model (NOAA-fed better).
- **Cristobal 2020.** A large outage: 251,000 customers out across 224 counties at 52 mph landfall wind. StormSight forecast 153,000, too low by 39%. Of 11 counties above 20%, 1 was in its top list. Error 2.0 per 100 against 2.1 for the NOAA-fed model (StormSight better).
- **Fay 2020.** A large outage: 286,000 customers out across 217 counties at 52 mph landfall wind. StormSight forecast 240,000, within 16% of the total. No county passed 20%, but 1 were in its top list (false alarms). Error 0.6 per 100 against 0.6 for the NOAA-fed model (level).
- **Hanna 2020.** A large outage: 290,000 customers out across 41 counties at 92 mph landfall wind. StormSight forecast 326,000, within 13% of the total. Of 10 counties above 20%, 8 were in its top list. Error 8.2 per 100 against 8.5 for the NOAA-fed model (StormSight better).
- **Isaias 2020.** A very large outage: 5.54 million customers out across 524 counties at 92 mph landfall wind. StormSight forecast 1.87 million, too low by 66%. Of 129 counties above 20%, 63 were in its top list. Error 7.7 per 100 against 7.2 for the NOAA-fed model (NOAA-fed better).
- **Laura 2020.** A very large outage: 1.10 million customers out across 253 counties at 150 mph landfall wind. StormSight forecast 1.04 million, within 5% of the total. Of 70 counties above 20%, 61 were in its top list. Error 6.7 per 100 against 7.5 for the NOAA-fed model (StormSight better).
- **Sally 2020.** A large outage: 708,000 customers out across 166 counties at 109 mph landfall wind. StormSight forecast 500,000, within 29% of the total. Of 22 counties above 20%, 14 were in its top list. Error 5.6 per 100 against 6.4 for the NOAA-fed model (StormSight better).
- **Beta 2020.** A moderate outage: 64,000 customers out across 80 counties at 52 mph landfall wind. StormSight forecast 75,000, within 18% of the total. No county passed 20% and none was flagged. Error 0.9 per 100 against 1.0 for the NOAA-fed model (level).
- **Delta 2020.** A large outage: 915,000 customers out across 205 counties at 98 mph landfall wind. StormSight forecast 847,000, within 7% of the total. Of 63 counties above 20%, 53 were in its top list. Error 5.5 per 100 against 4.6 for the NOAA-fed model (NOAA-fed better).
- **Zeta 2020.** A very large outage: 3.77 million customers out across 848 counties at 115 mph landfall wind. StormSight forecast 3.60 million, within 5% of the total. Of 140 counties above 20%, 107 were in its top list. Error 3.8 per 100 against 3.8 for the NOAA-fed model (level).
- **Eta 2020.** A large outage: 319,000 customers out across 203 counties at 63 mph landfall wind. StormSight forecast 500,000, too high by a factor of 1.6. Of 8 counties above 20%, 0 were in its top list. Error 2.7 per 100 against 2.3 for the NOAA-fed model (NOAA-fed better).
- **Claudette 2021.** A large outage: 276,000 customers out across 347 counties at 46 mph landfall wind. StormSight forecast 260,000, within 6% of the total. Of 12 counties above 20%, 0 were in its top list. Error 1.8 per 100 against 1.7 for the NOAA-fed model (NOAA-fed better).
- **Danny 2021.** A small outage: 47,000 customers out across 112 counties at 40 mph landfall wind. StormSight forecast 46,000, within 2% of the total. Of 1 counties above 20%, 0 were in its top list. Error 1.1 per 100 against 1.2 for the NOAA-fed model (level).
- **Elsa 2021.** A very large outage: 1.25 million customers out across 676 counties at 63 mph landfall wind. StormSight forecast 661,000, too low by 47%. Of 26 counties above 20%, 1 was in its top list. Error 1.2 per 100 against 1.3 for the NOAA-fed model (StormSight better).
- **Fred 2021.** A moderate outage: 180,000 customers out across 180 counties at 63 mph landfall wind. StormSight forecast 122,000, within 32% of the total. Of 9 counties above 20%, 3 were in its top list. Error 1.6 per 100 against 1.6 for the NOAA-fed model (level).
- **Henri 2021.** A large outage: 268,000 customers out across 92 counties at 63 mph landfall wind. StormSight forecast 330,000, within 23% of the total. Of 1 counties above 20%, 1 was in its top list. Error 0.6 per 100 against 0.7 for the NOAA-fed model (StormSight better).
- **Ida 2021.** A very large outage: 1.95 million customers out across 389 counties at 150 mph landfall wind. StormSight forecast 1.72 million, within 12% of the total. Of 53 counties above 20%, 47 were in its top list. Error 1.4 per 100 against 1.4 for the NOAA-fed model (StormSight better).
- **Mindy 2021.** A moderate outage: 128,000 customers out across 151 counties at 58 mph landfall wind. StormSight forecast 83,000, too low by 35%. Of 10 counties above 20%, 0 were in its top list. Error 1.6 per 100 against 1.6 for the NOAA-fed model (level).
- **Nicholas 2021.** A large outage: 539,000 customers out across 98 counties at 75 mph landfall wind. StormSight forecast 231,000, too low by 57%. Of 10 counties above 20%, 6 were in its top list. Error 6.4 per 100 against 6.9 for the NOAA-fed model (StormSight better).
- **Colin 2022.** A moderate outage: 212,000 customers out across 151 counties at 40 mph landfall wind. StormSight forecast 102,000, too low by 52%. Of 5 counties above 20%, 0 were in its top list. Error 2.2 per 100 against 2.4 for the NOAA-fed model (StormSight better).
- **Ian 2022.** A very large outage: 3.93 million customers out across 201 counties at 127 mph landfall wind. StormSight forecast 4.37 million, within 11% of the total. Of 59 counties above 20%, 24 were in its top list. Error 13.2 per 100 against 14.1 for the NOAA-fed model (StormSight better).
- **Nicole 2022.** A large outage: 561,000 customers out across 146 counties at 75 mph landfall wind. StormSight forecast 1.66 million, too high by a factor of 3.0. Of 7 counties above 20%, 5 were in its top list. Error 12.2 per 100 against 9.5 for the NOAA-fed model (NOAA-fed better).
- **Harold 2023.** A moderate outage: 73,000 customers out across 46 counties at 58 mph landfall wind. StormSight forecast 41,000, too low by 43%. Of 7 counties above 20%, 0 were in its top list. Error 2.6 per 100 against 2.6 for the NOAA-fed model (level).
- **Idalia 2023.** A large outage: 954,000 customers out across 292 counties at 115 mph landfall wind. StormSight forecast 817,000, within 14% of the total. Of 59 counties above 20%, 43 were in its top list. Error 3.4 per 100 against 3.1 for the NOAA-fed model (NOAA-fed better).
- **Ophelia 2023.** A moderate outage: 236,000 customers out across 203 counties at 69 mph landfall wind. StormSight forecast 263,000, within 12% of the total. Of 17 counties above 20%, 10 were in its top list. Error 2.6 per 100 against 2.7 for the NOAA-fed model (StormSight better).
- **Beryl 2024.** A very large outage: 2.90 million customers out across 130 counties at 92 mph landfall wind. StormSight forecast 1.36 million, too low by 53%. Of 41 counties above 20%, 32 were in its top list. Error 12.4 per 100 against 11.3 for the NOAA-fed model (NOAA-fed better).
- **Debby 2024.** A large outage: 976,000 customers out across 326 counties at 81 mph landfall wind. StormSight forecast 513,000, too low by 47%. Of 34 counties above 20%, 17 were in its top list. Error 3.7 per 100 against 3.7 for the NOAA-fed model (level).
- **Francine 2024.** A large outage: 527,000 customers out across 115 counties at 104 mph landfall wind. StormSight forecast 716,000, within 36% of the total. Of 26 counties above 20%, 23 were in its top list. Error 8.1 per 100 against 5.6 for the NOAA-fed model (NOAA-fed better).
- **Helene 2024.** A very large outage: 5.88 million customers out across 664 counties at 138 mph landfall wind. StormSight forecast 5.41 million, within 8% of the total. Of 255 counties above 20%, 219 were in its top list. Error 9.8 per 100 against 12.1 for the NOAA-fed model (StormSight better).
- **Milton 2024.** A very large outage: 3.60 million customers out across 50 counties at 115 mph landfall wind. StormSight forecast 2.61 million, within 27% of the total. Of 31 counties above 20%, 27 were in its top list. Error 13.7 per 100 against 15.0 for the NOAA-fed model (StormSight better).
- **Chantal 2025.** A moderate outage: 176,000 customers out across 122 counties at 52 mph landfall wind. StormSight forecast 233,000, within 32% of the total. Of 4 counties above 20%, 0 were in its top list. Error 2.4 per 100 against 2.1 for the NOAA-fed model (NOAA-fed better).

## Totals

- Lowest error on: StormSight 26 storms, NOAA-fed 17 storms, Weather only 3 storms.
- StormSight has lower error than the NOAA-fed model on 28 of 46 storms.
- Customers out over all storms: true 56.6 M, StormSight 44.5 M (79% of the true total), NOAA-fed 40.9 M.
- Storms with at least one county above 20%: 42; the five largest hold 50% of all such counties.
