# Predicting hurricane power outages with computer vision: a guided walk-through

This report is written to teach you what we built, why we built it that way, and what the results mean, so that you can explain it to the group in your own words. It assumes no background in machine learning or meteorology. Every technical word is explained the first time it appears, and there is a short glossary at the end in case you forget one. The figures are in `figures/cnn/`, and the code that produced everything is in `cnn/`.

The single most important thing to take away is this: **we judge the project only by predictions that could have been made before the storm arrived.** Many of the impressive-looking numbers you may see elsewhere (including some of ours from earlier in the week) quietly use information that only exists after the storm, and those numbers are not a fair measure of a forecasting tool. Section 4 explains this carefully, and the headline results in Section 7 are all of the honest kind.

---

## 1. What problem are we solving?

When a hurricane is approaching, power companies have to decide where to send repair crews, trucks and spare equipment before the storm arrives, because once roads are flooded and trees are down it is too late to reposition them. Our project tries to help with that decision by predicting, for every county near the storm, what share of its electricity customers will lose power at the worst moment of the storm. We call that number the **peak outage share**: if a county has 100,000 customers and at the worst point 40,000 of them are without power, its peak outage share is 0.40, or 40%.

The answers we learn from come from a government dataset called **EAGLE-I**, which records, every fifteen minutes, how many customers are without power in each US county. For each storm and each county within 300 km of the storm's path, we look at the eight days around landfall and take the highest number of customers out, divided by the number of customers in the county. That gives us 10,567 examples spread over 46 hurricanes and tropical storms from 2016 to 2025, covering 1,677 different counties. Most of these examples are mild: in half of them, fewer than 2.7% of customers lost power, and only about one in six (16%) had a severe outage of more than 20%. Keep that in mind, because it explains a lot of the behaviour you will see later.

![How the pieces fit together](../figures/cnn/01_pipeline.png)

## 2. Why the number of storms matters more than the number of examples

It is tempting to think that 10,567 examples is a lot, but it is not quite that simple. All the counties hit by the same storm share the same storm, so their outcomes are tied together: if a storm turned out stronger than expected, almost every county along its path will have more outages than predicted, all at once. That means the counties from one storm are not hundreds of independent pieces of evidence; they behave more like one big piece of evidence. The fair way to think about it is that we have **46 independent experiments**, one per storm.

This is why we test every model with a method called **leave-one-storm-out**. We pretend one storm has not happened yet, train the model on the other 45 storms, and ask it to predict the counties of the storm it has never seen. Then we put that storm back, take out the next one, and repeat, 46 times in total. In the end, every county has a prediction that was made by a model that had never seen that county's storm, which is exactly the situation a utility faces when a new hurricane is coming.

## 3. How we measure how good a prediction is

We use two scores, and it helps to understand what each one rewards.

The first is the **mean absolute error**, usually shortened to **MAE**. For every county we take the difference between what the model predicted and what actually happened, ignore whether it was too high or too low, and average those differences. If the model says 10% and the truth is 30%, that county contributes 0.20 to the average. A smaller MAE is better. Because most counties have very small outages, a model can get a decent MAE simply by predicting small numbers everywhere, which is why we never look at MAE on its own.

The second is the **Spearman rank correlation**, written **ρ** (the Greek letter rho). Instead of asking whether the numbers are right, it asks whether the model puts the counties in the right order: does the county the model thinks will be hit hardest actually end up among the hardest hit, and so on down the list? A value of 1 means the order is perfect, 0 means the order is no better than random, and values in between measure partial agreement. For a utility deciding where to send crews first, getting the order right is often more useful than getting the exact percentages right, so we treat ρ as our main score.

For each storm we compute both scores, and then we average them across the 46 storms. When we compare two models, we also compute a **95% interval** for the difference between them. We get it by resampling the 46 storms many times (picking 46 storms at random, allowing repeats) and seeing how much the average difference moves around. If the whole interval sits above zero, we can be fairly confident the improvement is real and not just luck in which storms happen to be in our dataset; if the interval crosses zero, we cannot tell the two models apart, and we should say so rather than claim a win.

## 4. Honest predictions versus predictions that cheat

This is the most important idea in the whole project, so it is worth going slowly.

A forecast is only useful if it could have been made **before** the storm. Many datasets about hurricanes are written **after** the storm is over, and if we feed those into a model we are effectively letting it peek at the answer. The model will look impressive in testing, but it could never be used in real life, because in real life that information does not exist yet.

There were two places where our earlier work peeked without meaning to:

1. **The storm's track.** The storm features used since Milestone 1, such as how far each county is from the storm's centre and how strong the winds were nearby, came from a dataset called **HURDAT2**. HURDAT2 is the hurricane centre's *best track*, a careful reconstruction made after the season using every measurement collected during and after the storm. It knows exactly where the storm went and exactly how strong it was. A forecaster 36 hours before landfall only has the *forecast* track, which can be tens of kilometres off in position (the median miss in our storms was 37 km, and Ian's was 123 km) and quite far off in strength.
2. **The weather maps.** The **HRRR** maps of wind gusts and rainfall, which helped so much in our first experiment, are a weather model's reconstruction of what actually happened, hour by hour, during the storm. They are measurements of the event itself, not predictions of it.

So we now build every model in two versions. The **honest** version only uses information that the National Hurricane Center (NHC) had published about **36 hours before landfall**, which is roughly when utilities make their big staging decisions. The **after-the-fact** version uses the best track and the real weather. We report the after-the-fact version only as an **upper bound**, meaning "this is how well we could do if our weather forecast were perfect". The honest version answers the real question, and it is the one we judge the project by.

Figure 6b shows what this means in practice. The orange line is where forecasters expected the storm to go 36 to 38 hours before landfall, and the dashed black line is where it actually went. For Michael the forecast position was nearly perfect (although, as Section 7.2 explains, its strength was badly underestimated), but for Ian the forecast pointed at Tampa, well north of where the storm really came ashore, and any honest model is stuck with that mistake.

![What the honest model is allowed to know](../figures/cnn/06b_forecast_vs_actual.png)

Some storms are hard to treat honestly, because they formed very close to the coast. A few weak tropical storms received their first official advisory only a few hours before landfall (Mindy in 2021 had four hours of warning), and Colin in 2022 was first named after it had already reached the coast. For those storms we use the earliest advisory that was published before landfall, and if there was none we give the model no storm information at all. That is unfair to the model, but it is fair to reality: if nobody had issued a forecast, nobody could have used one.

## 5. The data we gathered, and why each piece might matter

It helps to sort our inputs by the question each one answers.

**Where will the storm go and how strong will it be?** (honest)
- The **NHC forecast advisory**, which gives the forecast centre of the storm every 12 hours out to five days, along with the forecast strongest wind. From it we compute the same things the old best-track features measured, but against the forecast: how far each county is from the forecast path, whether it is on the right-hand side of the path (in the Northern Hemisphere the right side of a hurricane usually has the strongest winds, because the storm's forward motion adds to its spin), how fast the storm is moving, and how strong it is forecast to be when it passes the county.
- The **NHC wind-speed probabilities**, which give, for every place on a map, the forecast chance of experiencing tropical-storm-force winds (34 knots, about 39 mph), 50-knot winds, and hurricane-force winds (64 knots, about 74 mph). These capture how wide the storm is and how uncertain the track is.

**How vulnerable is the county?** (honest, because these are known in advance)
- **Utility information** from the Energy Information Administration's annual survey (EIA-861): how many utilities serve the county, whether they are investor-owned companies, cooperatives owned by their customers, or city-run, how large they are, and their normal reliability record (SAIDI is the average number of minutes per year a customer is without power on ordinary days; SAIFI is the average number of interruptions per year).
- The CDC's **Social Vulnerability Index**, which includes the share of homes that are mobile homes, the share of people living in poverty, the share over 65, and housing density.
- The **transmission-line map** from the federal HIFLD database, which tells us how many kilometres of high-voltage line run through the county.
- **Distance to the coast** and **elevation** at 25 random points in the county, which matter for flooding and storm surge.
- **Soil moisture** from the HRRR weather model at the time the forecast is issued, because trees are much more likely to topple when the ground is already soaked.
- **Satellite images** of the county from before its first storm, described further in Section 6.

**What actually happened?** (after the fact; used only for the upper bound)
- The **HURDAT2 best track** and the **HRRR** maps of real wind gusts and rain (Figure 6).

![What the storms looked like and what they did](../figures/cnn/06_storm_maps.png)

## 6. The models, explained from the ground up

### 6.1 XGBoost: a committee of simple yes-or-no questions

Most of our comparisons use a method called **XGBoost**. Imagine trying to guess a county's outage by asking a short chain of yes-or-no questions: "Is the county within 50 km of the forecast track? If yes, is the forecast wind above 80 knots? If yes, is more than 10% of the housing mobile homes?" At the end of each chain you write down a guess. That chain is called a **decision tree**. A single tree is crude, so XGBoost builds 300 small trees one after another, where each new tree is built specifically to correct the mistakes the earlier trees are still making, and the final prediction adds all their contributions together. It is a reliable workhorse for tables of numbers like ours, and it is our yardstick for whether the more complicated vision models are worth the effort.

### 6.2 What a convolutional neural network is

A **neural network** is a large mathematical function with millions of adjustable numbers inside it, called **weights**. We show it an example, compare its answer with the right answer, and nudge every weight slightly in the direction that would have made the answer better. Repeat that over thousands of examples and the weights gradually settle into values that make good predictions. Each full pass over the training examples is called an **epoch**.

A **convolutional neural network**, or **CNN**, is a neural network designed for images. Its first layer slides many small filters (a few pixels wide) across the image, and each filter responds to a simple pattern, such as an edge, a patch of green, or a bright spot. The next layer slides filters over the output of the first one, so it responds to combinations of simple patterns, such as "a line of trees along a road". After several layers, the network is responding to complex, meaningful structures. The crucial point is that nobody tells it which patterns to look for; it discovers them because they help it make better predictions.

### 6.3 The problem with training a CNN on outages, and our way around it

A CNN with millions of weights needs a great deal of labelled examples to learn from, and we only have 46 storms. If we trained a CNN directly to predict outages from satellite images, it would simply memorise which counties had big outages instead of learning anything general.

The trick we used is to train the CNN first on a **different question that has free answers for every pixel**, and only afterwards connect it to outages. This first stage is called a **pretext task**, because it is a stand-in task chosen for the practice it provides. We used two free maps as answers:

- **ESA WorldCover**, which labels every 10-metre square of the Earth as tree cover, shrubland, grassland, cropland, built-up area, water, wetland and so on;
- **Meta's global canopy height map**, which gives the height of the trees in metres.

With those, every single pixel of every satellite tile is a labelled example, so our 13,416 satellite tiles (8 per county, each 2.56 km across, all taken before the county's first storm) provide hundreds of millions of training examples instead of 10,567. A CNN can genuinely be trained from scratch on that.

The CNN shape we used is called a **U-Net**. It first squeezes the image down through several layers into a compact summary (the **encoder**), and then expands that summary back up into a full-size map (the **decoder**), so that it can draw a land-cover label and a tree height for every pixel. Once it is trained, we throw away the decoder and keep the encoder, which has learned to describe a satellite tile in terms of what matters for drawing land cover and tree height: trees, buildings, roads, water. We use those descriptions (512 numbers per tile, averaged over a county's eight tiles and then squeezed into 16 summary numbers) as extra inputs to the outage model.

As a comparison, we also used **SSL4EO**, a CNN that other researchers trained on millions of Sentinel-2 images for general purposes. We do not retrain it; we just use its descriptions of our tiles.

**How well did the U-Net learn?** We trained it twice. The first time, the tree-height answers were still being prepared (they come from very large files that take hours to process), so only about half of the pixels had a height answer and land cover did most of the teaching. Once every pixel had both answers, we trained it again from scratch for 20 epochs, which took about two hours on the laptop's graphics chip. The numbers below are for that second version. After every epoch we checked it on 1,848 tiles from counties it was never trained on (about one county in seven was held aside for this), and Figure 10 shows those learning curves.

On those unseen counties, the U-Net labels **88% of pixels** with the correct land-cover class. A stricter score, called **IoU** (intersection over union: of all the pixels that are either truly trees or predicted to be trees, the share that are both), is 0.88 for trees, 0.84 for water, 0.79 for cropland and 0.56 for built-up areas, but much lower for rare classes like bare ground and mangrove that it rarely saw. Its tree-height drawings are off by **2.5 metres** on average. To put that in context, the average tree height in these tiles is about 6 metres, and simply guessing that average everywhere would be off by 6.6 metres, so the U-Net removes about 60% of the error of the simplest possible guess. Training on the complete height answers also made the U-Net better than the first version when both are checked on the same complete answers (2.5 metres instead of 2.6, and 88.1% of land-cover pixels correct instead of 87.8%).

![U-Net training](../figures/cnn/10_unet_training.png)

One thing to notice in the left panel is that the training loss (how wrong it is on the tiles it learns from) and the validation loss (how wrong it is on counties it never sees) fall together and end up almost on top of each other. If the network were simply memorising its training tiles, the training loss would keep falling while the validation loss stalled or rose. Because they move together, we can be confident that it learned general rules about what landscapes look like from space, not facts about particular places.

Figure 11 shows what it draws for five tiles it never trained on, next to the real answers. It is worth looking at closely: the U-Net was only ever shown the colours of the satellite image, and it has learned to pick out fields, forests, rivers, roads and towns, and to estimate how tall the trees are, well enough that its drawings are hard to tell apart from the official maps.

![U-Net examples](../figures/cnn/11_unet_examples.png)

Figure 12 gives a feel for the 512-number descriptions the encoder produces. For each of two of the main directions along which those descriptions vary, it shows the six tiles at each extreme. One direction runs from neat, irrigated farmland to dry scrubland criss-crossed by oil-field roads, and another runs from a patchwork of fields, wetland and river to solid, unbroken forest. In other words, the descriptions capture exactly the kind of landscape differences we hoped might matter for power lines.

![What the descriptions capture](../figures/cnn/12_embedding_extremes.png)

### 6.4 The storm-map CNN

The second CNN looks at the storm rather than the ground. For each county it receives a small map, 48 by 48 grid cells (about 144 km across), centred on the county. In the honest version, the map's layers are the NHC chance of 34-, 50- and 64-knot winds, the distance to the forecast track, and the forecast peak wind; a sixth layer marks which cells are inside the county. The CNN reads that map, and its output is combined with the county's other facts to produce the prediction. The idea is that the CNN can notice the shape of the threat around a county (for example, whether the worst winds pass just to its east or straight through it) in a way that a single number like "distance to track" cannot. It is trained from scratch, 46 times over in the leave-one-storm-out test, and each prediction is the average of two training runs with different random starting points.

**How well did the storm-map CNN do?** Honestly, not as well as XGBoost. In the honest version it reaches a ranking skill of 0.396, which is only slightly above the honest baseline (0.379; the difference of 0.017 is smaller than its uncertainty, with an interval of −0.014 to +0.051) and clearly worse than the honest XGBoost model with the same information (0.456); the gap of 0.06 has a 95% interval of 0.035 to 0.084, so it is a real difference. Averaging the CNN's predictions with XGBoost's did not improve the ranking either, although it reduced the error very slightly. Giving the CNN our U-Net's satellite descriptions as well did not change anything either (ρ = 0.394 instead of 0.396; this test used the first version of the U-Net).

There are two good reasons for this result, and they are worth understanding rather than hiding. First, the honest storm maps are mostly smooth patterns calculated from the forecast track, so they contain little information that the table of numbers does not already have; there is not much for a CNN to discover. Second, a CNN has to learn its own way of combining inputs, and with only 46 storms it does not have enough independent examples to learn that better than XGBoost's simple questions. In the after-the-fact version, where the maps show the real, detailed weather, the CNN does much better (ranking skill 0.533 and the lowest error of any model), which shows that the method works when the map carries real information.

Figure 13 opens up the honest CNN for one storm it never saw, Helene. For three counties it shows the forecast maps the CNN received and a **saliency map**, which highlights the pixels whose small changes would change the CNN's prediction the most. That is a way of seeing where the network is "looking".

![Storm CNN saliency](../figures/cnn/13_cnn_saliency.png)

The top row is the most instructive picture in this report. Burke County, in the mountains of western North Carolina, lost power for every single customer during Helene. Yet 36 hours before landfall the forecast maps around it showed only a moderate chance of tropical-storm-force winds, essentially no chance of hurricane-force winds (the second column is empty), and a forecast peak wind that was low because the storm was expected to have weakened by the time it got that far inland. Given that picture, the CNN predicted 9%, and a human forecaster looking at the same maps would probably have guessed something similar. The saliency map shows the network paying attention to the edges of the county and to the band of higher wind probability to the north-east, which is a sensible place to look; the problem is not where it looks but that the information it needed (that Helene would bring extreme rain and destructive wind to the mountains) was not in the forecast it was given.

## 7. Results

### 7.1 The honest headline

Here is the result that matters, using only information available about 36 hours before landfall and scored on storms the model never saw.

- **The honest baseline**, which knows only the forecast track and the size of each county, ranks counties with ρ = 0.379 and has an MAE of 0.088.
- **Adding the county data** (utilities, reliability, vulnerability, power lines, coast and elevation) is the single most useful step. On its own it raises ρ to 0.458, an improvement of 0.079 with a 95% interval of 0.050 to 0.110, so it is clearly real, and it ranks counties better for 39 of the 46 storms. Putting all the honest data together (forecast track, NHC probabilities, county data and soil moisture) gives almost exactly the same result, ρ = 0.456.
- **Adding the NHC wind probabilities** on top of the forecast track makes no measurable difference (+0.004, interval −0.010 to +0.018), because the probabilities are mostly calculated from the same forecast track (Section 7.4 explains why this is not a contradiction).
- **Adding satellite images does not measurably help.** Our own U-Net's descriptions give ρ = 0.455 and SSL4EO's give 0.464, compared with 0.456 without images; both differences are smaller than their uncertainty (for SSL4EO, +0.008 with an interval of −0.003 to +0.019; for our U-Net, −0.000 with an interval of −0.013 to +0.011), and the image versions win for only 25 and 22 of the 46 storms, which is about what you would expect from a coin toss.
- **Adding the HRRR weather model's own forecast**, available for the 36 storms since mid-2018, lowers the error slightly (MAE 0.083 instead of 0.086 on those storms, with an interval that just excludes zero) but does not improve the ranking. The forecast HRRR runs that existed 36 hours ahead only reached as far as about landfall, so they miss most of the damaging wind inland (Figure 6c).
- **The best honest model** is therefore XGBoost with the forecast track, the NHC probabilities and the county data, with ρ ≈ 0.46 and MAE ≈ 0.086. The satellite and weather-forecast additions can be included or left out without changing the conclusion.
- **Update: adding each county's own ordinary-day outage history** (from the two years of EAGLE-I records before each storm) raises the honest ranking skill to **0.535**, the largest single gain after the county data. This is now the best honest model; Section 7.8 explains it and the checks behind it.
- **Update: averaging that model with a storm transformer**, a neural network in which every county of a storm looks at every other county, raises honest ranking skill further, to **about 0.55** (+0.018, interval +0.008 to +0.028), and lowers the average error by 4%. This is the first neural-network result in the project that clearly improves the best honest forecast; Section 7.10 explains it and the checks behind it.
- **Update: three further changes raise honest ranking skill to about 0.58 and, more usefully, make the model much better at saying which counties will be hit.** They are a gust forecast from a global weather model, a way of training that accounts for the forecast being uncertain, and a slightly sharper outage history. Of the counties the model flags as likely to lose more than 20% of their customers, 59% now really do, up from 52% for the model above and 47% for XGBoost alone. Section 7.11 explains all three and the checks behind them.

So, to answer the question the project started with: **satellite imagery and CNNs, used honestly, do not yet beat a well-built table of county facts plus the official forecast.** The thing that limits honest prediction most is the accuracy of the storm forecast itself, not the detail we have about the ground.

![HRRR forecast against real weather](../figures/cnn/06c_hrrr_forecast_vs_real.png)

![Honest comparison](../figures/cnn/02_honest_comparison.png)

![Scoreboard](../figures/cnn/03_scoreboard.png)

### 7.2 What honesty costs

When we swap the best track for the forecast track and keep everything else the same, the baseline's ranking skill drops from 0.460 to 0.379, and its MAE rises from 0.075 to 0.088. That drop is the price of not peeking, and it is large: almost a fifth of the ranking skill (18%) disappears. Figure 3b shows the same comparison for the best models.

![The price of honesty](../figures/cnn/03b_honesty_gap.png)

A big part of that cost comes from mistakes in the track forecast itself. Figure 9 plots, for every storm, how far the forecast track was from the real landfall point against how much skill the honest model lost. Storms whose track forecast was within about 10 km of the real landfall point (Delta, Imelda, Mindy, Bertha) lose almost nothing, while storms whose forecast was off by 75 to 125 km (Ian, Helene, Matthew, Sally, Beryl) lose the most. The pattern is not perfect: Michael's forecast was only 16 km off and it still lost a fair amount, because the forecast badly underestimated how strong Michael would become (105 knots forecast, 140 knots at landfall), and track error only measures position. The two quantities have a rank correlation of 0.55, which tells us that the most valuable improvement for an honest model would be a better storm forecast, or a way of spreading the prediction across the range of tracks the storm might take, rather than more county detail.

![Track error explains much of the honesty gap](../figures/cnn/09_track_error.png)

### 7.3 Storm by storm and on the map

Averages hide a lot, so Figure 4 shows the honest scores for every storm. The model does well on large, well-forecast hurricanes and poorly on weak, disorganised storms, which is understandable: when a storm only causes scattered outages of a few percent, the order of counties is close to random, and no model can do much.

![Per storm](../figures/cnn/04_per_storm.png)

Figure 7 shows what the predictions look like on the map for four big storms that the model never saw. Look at Ian: the honest model puts the worst outages around Tampa, because that is where the forecast said the storm would go, while in reality the worst outages were further south. Look also at Helene, where the honest model sees the impact near the coast but badly underestimates the extraordinary damage far inland in Georgia and the Carolinas. Part of the reason is that Helene's forecast track was 88 km off at landfall, but the bigger reason is that very few storms in our training data kept damaging winds so far inland, so the model has learned that counties hundreds of kilometres from the coast rarely lose much power.

![Prediction maps](../figures/cnn/07_prediction_maps.png)

### 7.4 What the honest model relies on

Figure 8 shows how much each input contributed to the honest XGBoost model's decisions. The single most used input is the NHC chance of 50-knot winds, followed by the storm's forecast forward speed, which side of the forecast track the county is on, and the storm's current and forecast strength; after those come the size of the local utility, its normal reliability record, and the county's distance from the coast. This matches what we would expect physically, which is reassuring: the model is not latching onto something strange.

You might notice what looks like a contradiction. In Section 7.1, adding the NHC wind probabilities to the forecast track made no measurable difference, yet here the 50-knot probability is the input the model uses most. Both are true, and the reason is a useful thing to understand. The NHC probabilities are themselves calculated from the forecast track and strength, so they mostly repeat information the model already has. When both are available, the model happily uses the probability (it is a convenient, ready-made summary), but if we take it away the model gets the same information from the track features instead, so the score does not change. "How much a model uses an input" and "how much that input adds" are different questions, and only the second one tells you whether the data were worth collecting.

![Feature importance](../figures/cnn/08_feature_importance.png)

### 7.5 How much does it help to wait for a later forecast?

Everything above uses the forecast issued about 36 hours before landfall, but a utility gets a new forecast every six hours, and each one is better than the last. To see how much that matters, we rebuilt the honest features from the advisory issued 72, 48, 24 and 12 hours before landfall and scored the same two models at each lead time (Figure 15).

| Hours before landfall | 72 | 48 | 36 | 24 | 12 |
|---|---|---|---|---|---|
| Honest baseline (forecast track only) | 0.343 | 0.352 | 0.379 | 0.409 | 0.426 |
| All honest data | 0.424 | 0.443 | 0.456 | 0.479 | 0.501 |

Three things stand out. First, skill rises steadily as landfall approaches, which is exactly what we would expect if the main limit is the accuracy of the storm forecast: every six hours the track and intensity forecasts improve, and the outage forecast improves with them. Second, the county data adds about the same amount (0.07 to 0.09) at every lead time, so it is worth having however early the decision is made. Third, even twelve hours before landfall the honest model (0.50) stays below the after-the-fact ceiling (0.56), because even a 12-hour forecast is not a perfect description of what the storm will do.

The shaded bands in Figure 15 show how uncertain each average is on its own. Be careful not to read overlapping bands as "no difference": the same storms are scored at every lead time, so the differences between lead times can be more certain than the bands suggest, and the steady rise across all five lead times is itself good evidence that the trend is real.

![Lead time](../figures/cnn/15_lead_time.png)

### 7.6 The upper bound, for reference

If we let the model peek at the real weather and the real track, the best XGBoost model reaches a ranking skill of 0.562, and the after-the-fact storm-map CNN reaches 0.533 with the lowest error of any model (MAE 0.068). These are useful only as a ceiling: they tell us that with a perfect weather forecast, outage prediction would be noticeably better, so improvements in weather forecasting translate directly into better outage forecasts.

![After the fact comparison](../figures/cnn/02b_after_the_fact_comparison.png)

### 7.7 A second, more direct look at the satellite images

The first time we used the U-Net, we gave XGBoost sixteen abstract summary numbers per county, and those numbers did not help. That left open an important question: was the land really unimportant, or had we simply handed it over in a form that the model could not make sense of? So we went back and asked the land question in three more direct ways.

**Turning the U-Net's drawings into plain measures.** For every one of the 13,416 satellite tiles, we let the U-Net draw its land-cover map and its tree-height map, and then we counted things in those drawings that a person can understand and that plausibly matter for power lines: the share of the tile covered by trees, the average height of those trees, the share covered by trees at least 10 metres tall, the share covered by buildings, the share of buildings that have a tree within 30 metres (close enough to fall on the line that feeds them), the share of buildings with a tall tree within 30 metres, the share of the tile that is trees standing within 30 metres of buildings, and, for comparison, the shares of water and cropland. We then averaged those measures over each county's eight tiles. We deliberately used the U-Net's own drawings rather than the official ESA and Meta maps it learned from, and the reason is honesty: the official maps were made in 2020 and 2021, which is after some of our storms, so a county whose forests were flattened by Hurricane Michael in 2018 would appear on those maps with fewer trees *because of* the storm, which is information leaking backwards in time. The satellite photos we gave the U-Net were all taken before each county's first storm, so its drawings describe the land as it was beforehand. (We also ran everything with the official maps, and the results were almost identical, which is a reassuring sign that the U-Net's drawings are accurate enough for this purpose.)

**Letting the land interact with the wind.** Trees only bring down power lines when the wind is strong enough to break them, so a forested county in a light breeze should be no different from a bare one. A model as data-starved as ours may not discover that kind of "only when" relationship by itself, so we built it in directly, by multiplying each tree measure by the forecast chance of 50-knot and of 64-knot winds. We did this in two ways: once for the county as a whole, and once tile by tile, so that each tile's trees are multiplied by the forecast wind probability at that tile's own location before averaging. The second version is meant to catch the case where a county's forests are in its calm half and its towns in its windy half.

**Checking whether the land explains the model's mistakes.** Separately from any scoring, we took the honest model F's predictions for every county and storm, measured how far off each one was (on a scale where a positive number means the county lost more power than predicted), and asked, storm by storm, whether counties with more trees, taller trees or more buildings near trees were the ones where the model fell short. Then we averaged that answer over the storms and put a 95% interval around it, so that one unusual storm cannot drive the result.

**What we found.** As extra inputs to XGBoost, none of the new land measures improved the honest forecast, whether used plainly, as interactions with the wind, or both together: every version scored within a few thousandths of the model without them, and every interval comfortably included zero.

| Honest model | Ranking skill (ρ) | Average error (MAE) | Change in ρ against F (95% interval) |
|---|---|---|---|
| F | 0.456 | 0.0860 | |
| F + plain land measures | 0.454 | 0.0863 | −0.002 (−0.011 to +0.006) |
| F + land × forecast wind | 0.454 | 0.0860 | −0.002 (−0.011 to +0.007) |
| F + both | 0.452 | 0.0857 | −0.004 (−0.015 to +0.006) |
| F + plain land measures from the 2021 maps (for comparison only) | 0.454 | 0.0861 | −0.001 (−0.011 to +0.008) |

The check on the model's mistakes, however, did find something, and it is the first real sign in this project that the satellite images carry useful information. Among all counties, no land measure lines up clearly with the model's mistakes. But among the counties that were forecast to be in the windiest quarter (the ones with the highest forecast chance of 50-knot winds), counties with **taller trees** consistently lost more power than the model predicted. The within-storm correlation between tree height and the model's shortfall is 0.11, with a 95% interval of 0.03 to 0.19, which does not include zero; the share of tall trees shows the same pattern a little more weakly (0.09, interval 0.004 to 0.17). Put in more concrete terms, if in each storm we split the windiest counties into the half with taller trees and the half with shorter trees, the taller-tree half did worse than predicted in 20 of 31 storms, and on average it lost about **1.28 times** as much power, relative to its prediction, as the shorter-tree half (95% interval 1.02 to 1.62 times). Figure 17 shows both views: the left panel shows every measure, and the right panel shows that storm-by-storm comparison, one dot per storm.

![Land measures and the model's mistakes](../figures/cnn/17_land_residuals.png)

This is exactly the pattern you would expect from how power actually fails in hurricanes: in strong wind, tall trees fall on distribution lines, and the taller and denser they are, the more lines they take down. It is also not a pattern the county data can capture, because nothing in the utility records or the vulnerability index says how tall a county's trees are, so it is genuinely something the satellite images add.

**Why, then, does it not improve the forecast?** It is natural to ask how a measure can explain part of the model's mistakes and yet not improve the model when we add it. There are three reasons, and they are worth understanding because they apply to almost any small effect in a small dataset. First, the effect is small relative to everything else going on: outages in our data range from almost nothing to every single customer, a spread of a hundred times or more, whereas tall trees shift the outcome by roughly a quarter in one part of the data. Second, it only shows up in the windiest quarter of counties, so it is a pattern hidden inside a subset, and XGBoost has to discover both the subset and the pattern inside it from just 46 storms. Third, every extra input gives XGBoost more chances to latch onto coincidences in the training storms, and that extra noise roughly cancels the small genuine gain. We tested this directly by adding only tree height and tree height multiplied by forecast wind, which is a generous test because we picked those inputs after seeing the result, and it still made no measurable difference (ρ 0.451 instead of 0.456, interval −0.012 to +0.003).

**How much weight to put on this.** It is a real but modest finding, and two cautions should go with it when you present it. We looked at nine measures in two groups of counties, so finding one or two intervals that exclude zero is a little less surprising than it would be for a single pre-planned test; on the other hand, the measures that came out are exactly the ones the physics predicts, the tree-height measures all point the same way, and the finding repeats almost unchanged with the official maps. The fair summary is this: **the satellite images tell us something true about where outages will be worse than expected (tall trees in strong wind), but with 46 storms, the effect is too small to make the overall forecast measurably better.** With more storms, or with more storm-like events such as derechos and ice storms (where falling trees are also the main cause of outages), it is the first thing we would expect to start paying off.

### 7.8 Three more kinds of information, and the one that worked

After the satellite images turned out to add little, we went looking for other honest information that might genuinely improve the forecast. We tried three ideas, in the order of how promising they looked, and we report all three, including the two that did not work, because a negative result is still a useful thing to know.

**Idea 1: each county's own outage history (this one worked).** EAGLE-I records how many customers are without power in every county every 15 minutes, not only during hurricanes but on every ordinary day of the year, through thunderstorms, small wind events, equipment failures and so on. That ordinary record says something very local about how fragile a county's grid is: a county whose lines run through dense woods, or whose equipment is old, loses power more often in everyday weather, and it is likely to lose more of it when a hurricane comes. The utility reliability numbers we already had (SAIDI and SAIFI from EIA-861) are meant to capture the same thing, but each of them describes a whole utility at once, and a large utility may serve dozens of counties, so they cannot tell a fragile county from a sturdy one inside the same utility.

So, for every storm and every county, we went back through the two years of EAGLE-I records that ended just before that storm, left out the days inside any of our 46 hurricanes (so that the measure describes ordinary weather, not other hurricanes), and computed a handful of simple numbers: on what share of days more than 0.1%, 1% and 5% of the county's customers were out, how bad a typical bad day was (the 99th percentile), how bad the worst day was, and the average share of customers out. Because each number only uses days before the storm, this is completely honest. As a separate idea, we also gave the model the county's results in earlier hurricanes in our table (how many it had been through, and the worst and average share of customers who lost power).

The ordinary-day history made the largest improvement of anything we have tried since the county data itself. Ranking skill rose from 0.456 to **0.535**, an improvement of 0.079 with a 95% interval of 0.054 to 0.108, and the model with history ranked counties better for 38 of the 46 storms. Remarkably, almost any one of the history numbers on its own gives most of that gain (the average share of customers out on ordinary days, alone, gives +0.077), which is a good sign that the effect is robust and not an accident of one particular measure. The record from earlier hurricanes, on the other hand, adds nothing (+0.002), probably because the ordinary-day record already contains the same information with far more days behind it.

There was one thing we had to rule out before believing this. EAGLE-I does not cover every utility everywhere, especially in its early years, so a county that EAGLE-I only partly covers will show few ordinary outages *and* small hurricane outages, purely because of how it is recorded, and a model could learn that pattern without learning anything about real fragility. EAGLE-I only publishes coverage by state and year, so we used that: if we score only the storms in states where EAGLE-I tracked at least 90% (or at least 95%) of customers all year, the gain is still +0.05 to +0.06, with intervals that stay above zero. The gain is somewhat smaller there, so part of the improvement may come from coverage differences, but most of it survives where coverage is almost complete, which means that it mostly reflects real differences in how fragile each county's grid is. Figure 18 shows the storm-by-storm result and this coverage check.

![Outage history, storm by storm and by coverage](../figures/cnn/18_history.png)

**Idea 2: trees along the roads, for the whole county and the right year (this one did not improve the forecast).** The U-Net check in Section 7.7 found that tall trees in strong wind go with more outage than predicted, but it could only see eight small tiles per county. So we used the US Forest Service's Tree Canopy Cover maps, which cover the entire country at 30 m and are published for every year. For a storm in a given year we used the map of the year before, so the trees are measured before the storm. Because most local power lines run along roads, we combined the canopy maps with every road in the Census road files and measured, for every county, the average tree cover, the tree cover right beside the roads, the share of roadside that is heavily treed (at least half covered by trees), and the length of road per customer. We also cut each county into 3 km squares and weighted each square by the forecast chance of 50- and 64-knot winds at that square, so that trees in the part of the county facing the strongest forecast winds counted most.

None of these versions improved the forecast: adding them changed the ranking skill by between −0.009 and +0.004, always well inside the noise, and adding them on top of the outage history changed nothing either (0.5275 instead of 0.5270). The check on the model's mistakes, though, tells the same story as Section 7.7 with completely independent data: counties with more tree cover, more treed roadsides and more road per customer tend to lose somewhat more power than the model predicts (within-storm correlations around 0.05 across all counties and around 0.10 in the windiest quarter, several with intervals just above zero). So two separate sources of tree information, our own U-Net and the Forest Service maps, both say that trees matter, and both say that, with 46 storms, the effect is too small to sharpen the overall forecast.

**Idea 3: ensemble forecasts (this one did not improve the forecast).** The biggest weakness of the honest model is that the forecast track can be wrong (Section 7.2). Weather centres run "ensembles", the same forecast model started many times from slightly different conditions, and the spread of the resulting tracks shows how uncertain the forecast is. NHC keeps every ensemble member's track exactly as it was produced, so we collected, for each storm, every member that was available before the honest advisory: the US (GEFS), UK, Canadian and, in recent years, European ensembles, between 20 and 116 tracks per storm, plus the high-resolution hurricane models. For each county we computed the share of members that would bring 34-, 50- and 64-knot winds, the typical and the near-worst member wind, and how spread out the members' closest approaches were.

This made no difference (−0.004, interval −0.022 to +0.013). The ensemble numbers are sensible, but on their own they line up with the real outages slightly *less* well than the NHC wind-speed probabilities do (within-storm correlation 0.28 against 0.31). The reason is that the NHC probabilities are already an expert blend of exactly this kind of uncertainty: they are built by spreading the official forecast according to how wrong past forecasts have been, and the official forecast itself is made by forecasters looking at all of these ensembles. So the raw ensembles, 36 hours ahead, give the model nothing it does not already have.

| Honest model | Ranking skill (ρ) | Average error (MAE) | Change in ρ (95% interval) |
|---|---|---|---|
| F (forecast, NHC probabilities, county data, soil moisture) | 0.456 | 0.0860 | |
| F + ordinary-day outage history | **0.535** | 0.0849 | **+0.079 (+0.054 to +0.108)** |
| F + earlier-hurricane history | 0.457 | 0.0865 | +0.002 (−0.015 to +0.017) |
| F + both kinds of history | 0.527 | 0.0848 | +0.071 (+0.047 to +0.099) |
| F + whole-county and roadside tree cover, with wind weighting | 0.460 | 0.0859 | +0.004 (−0.006 to +0.014) |
| F + ensemble forecasts | 0.452 | 0.0846 | −0.004 (−0.022 to +0.013) |

The new best honest model is therefore **F plus the county's ordinary-day outage history, with ρ = 0.535**, which closes most of the gap to the after-the-fact baseline that cheats by using the real track (0.460) and, in fact, overtakes it.

### 7.9 Night lights from space: many more outage labels for a CNN to learn from

Every time a CNN in this project struggled, the underlying reason was the same: we only have about 10,500 outage numbers, one per county per storm, from 46 storms, and that is far too little for a network to learn from. So the most ambitious idea we tried was to find many more outage labels, at a much finer scale, using satellite images of the Earth at night.

**Where the labels come from.** NASA's Black Marble product photographs the night lights of the whole planet every night, at about 500 metres, using an instrument called VIIRS on the Suomi-NPP satellite, and it corrects each picture for moonlight, the viewing angle and the atmosphere. When a neighbourhood loses power, its lights disappear from these pictures, so comparing the nights just after a storm with the nights just before it gives a map of where the power went out. For every storm, we took the median of the clear nights from 3 to 16 days before landfall as the "before" picture of every pixel, and the first two clear nights after the storm passed that pixel's county as the "after" picture. We kept a pixel only if it is normally lit, and only if a clear night came within two nights of the storm passing, so that we measure the outage before most of the power has been restored. We then pooled the pixels into the same 3 km grid cells as the HRRR weather maps, weighting brighter pixels more, because brightness is a rough stand-in for the number of people living there. This gave us **283,950 lit 3 km cells** across the 46 storms, about 27 times as many outage labels as the county table.

Two details in building these labels mattered more than we expected. First, a storm can take two or three days to cross all of its counties, so we timed the "after" nights county by county rather than from the moment of landfall; otherwise, inland counties would have been photographed before the storm reached them. Second, ordinary night-to-night flicker makes a pixel look sometimes brighter and sometimes darker than usual, and if you cut every pixel off at "no loss" you turn that harmless flicker into an apparent loss of about 15% everywhere; letting individual pixels look brighter than usual, and only cutting off after averaging over a cell, removed most of that false loss.

**How good are these labels?** We checked them against EAGLE-I by adding the night-light loss up into counties and asking, storm by storm, whether the counties that went dark in the satellite pictures are the ones that EAGLE-I says lost power. For big, windy storms, they agree well: Beryl 0.55, Milton 0.55, Matthew 0.41, Michael 0.36, Sally 0.35, Dorian 0.34, Laura 0.33 and Ian 0.33. In these storms, counties where EAGLE-I recorded more than half the customers out lost, on average, about 35% to 40% of their light, compared with about 9% where nothing happened. For small storms, and for storms whose main damage was flooding rather than wind, the agreement is close to zero or even negative (Harvey −0.25, Danny −0.19, Colin −0.14), because when few people lose power the changes in the night pictures are mostly lingering cloud, flood water and ordinary flicker. Helene is a surprise (0.07): cloud seems to have stayed over the mountains for days, so the first clear nights came after much of the power had already been restored. Averaged over all 46 storms, the agreement is 0.17. So night lights are a good outage label for the big storms that matter most, and close to noise for the small ones.

**Learning from them.** We then trained two models to predict the night-light loss of every 3 km cell, giving them only honest information that was known about 36 hours before landfall: the NHC chance of 34-, 50- and 64-knot winds at that cell, the distance to the forecast track and the forecast peak wind; the cell's normal brightness and its tree cover and treed roadsides (Section 7.8); and the county's own data and ordinary-day outage history. The first model is XGBoost with one row per cell. The second is a small U-Net CNN that reads the whole stack of forecast and land maps around a storm, like a picture with thirteen colour channels, and draws a light-loss map for every cell at once, so that it can use the surroundings of each place and not just the place itself. Both were only ever tested on storms they had not been trained on, and their cell predictions were then added up into counties (weighted by brightness) and given to the county model as one extra input. For the training storms of the county model, those predictions were themselves made by night-light models that had never seen the held-out storm, so nothing about the storm being tested could leak in.

Both models learn something real. On storms they have never seen, they rank 3 km cells by how much light they will lose with a correlation of 0.24 (XGBoost) and 0.20 (CNN), and added up into counties they rank counties at about 0.24 on their own. But when we give those predictions to the best county model, which already has the forecast, the county data and the outage history, they add nothing: −0.001 for XGBoost (interval −0.006 to +0.005) and +0.002 for the CNN (interval −0.006 to +0.011).

Figure 19 shows why. For Michael and Beryl, the left column is what the satellite saw after the storm, the right column is what EAGLE-I recorded, and the middle column is what the honest CNN predicted 36 hours ahead. The satellite clearly picks out the right places: the Florida Panhandle and south-west Georgia for Michael, and the whole of Houston going dark for Beryl, matching EAGLE-I closely. The CNN's prediction, on the other hand, is faint and smooth: it raises the expected loss a little in the general area of the forecast winds, but it cannot foresee that Houston, specifically, would go dark. Beryl came ashore as a category 1 hurricane, and the near-total blackout in Houston was caused by trees and poles coming down across a dense, tree-covered city in winds that the forecast did not single out as extreme. Nothing in a 36-hour forecast contains that level of detail, so a model that only sees the forecast can only learn the broad pattern, and the county model already knows the broad pattern.

![Night lights against the honest CNN and EAGLE-I](../figures/cnn/19_nightlights.png)

**The two follow-up ideas you suggested.** Because night lights work well for big storms and poorly for small ones, we tried two ways of building that in.

*Interaction with storm size.* We gave the county model the night-light prediction multiplied by honest measures of how big the storm was forecast to be: the forecast peak wind, the county's forecast chance of 50- and 64-knot winds, and the share of the storm's counties with at least a 10% chance of 50-knot winds. The idea is to tell the model "trust the night-light prediction when a strong storm is coming, and ignore it otherwise". This gave +0.003 (interval −0.003 to +0.010) with the XGBoost predictions and +0.003 with the CNN's, which is exactly what the storm-size measure gives when it is added alone, so the night-light part contributes nothing extra.

*Training only on storms whose night lights can be trusted.* We retrained both night-light models using only training storms whose night lights are reliable, chosen in two fair ways that look only at the training storms themselves and never at the storm being predicted: storms whose night lights agreed with their own EAGLE-I record (a correlation of at least 0.2, which left 17 storms), and storms that were forecast to become hurricanes. Learning only from cleaner labels did make the night-light predictions themselves better: XGBoost trained on the 17 "agreeing" storms ranks counties at **0.28** on its own, the best of any night-light model. But added to the county model, every version still changed the ranking skill by between −0.002 and +0.001, well inside the noise.

| Night-light model | Cells (ρ) | Counties, on its own (ρ) | Added to F + history (change in ρ, 95% interval) |
|---|---|---|---|
| XGBoost, all storms | 0.24 | 0.24 | −0.001 (−0.006 to +0.005) |
| CNN, all storms | 0.20 | 0.24 | +0.002 (−0.006 to +0.011) |
| XGBoost, storms whose night lights agree | | **0.28** | −0.002 (−0.008 to +0.004) |
| XGBoost, forecast hurricanes only | | 0.26 | −0.000 (−0.006 to +0.005) |
| CNN, storms whose night lights agree | | 0.21 | −0.002 (−0.008 to +0.004) |
| CNN, forecast hurricanes only | | 0.20 | −0.002 (−0.008 to +0.004) |
| Any of the above × forecast storm size | | | between −0.006 and +0.003, all including zero |

**What this tells us.** The night-light work is the most genuinely "computer vision" part of the project, and it worked in the sense that matters for science: satellite pictures of the night turn out to be a usable outage map for big storms, available for every storm since 2012 and at a much finer scale than any county total, and a CNN trained on them learns, from the forecast alone, where outages are more likely. What it cannot do is beat a county model that already has the same forecast and the county's own outage history, because the honest forecast simply does not contain the neighbourhood-level detail that the night-light labels would let a model learn. If finer honest inputs become available, such as high-resolution wind forecasts that reach far inland, or maps of the distribution lines themselves, the night-light labels are exactly what would let a CNN take advantage of them. Night lights would also be valuable for a different, after-the-storm task, such as quickly mapping where power is out when utility reports are missing, but that is not forecasting.

### 7.10 Transformers: letting the counties of a storm look at each other

A transformer is the kind of neural network behind modern language models and many recent computer-vision models. Its central idea, called *attention*, is that every item in the input (a word in a sentence, a patch in an image) gets to look at every other item before deciding what it means. We tried transformers in two ways: as a better way of describing the satellite images, and as a new way of predicting a whole storm at once.

**Transformers for the satellite images (no gain).** The pretrained model we used before (SSL4EO, Section 6.3) is a CNN. The same research group also released *vision transformers* (ViTs), trained on millions of Sentinel-2 images with two newer self-taught methods called DINO and MAE. We ran both ViTs on all 13,416 of our satellite tiles, which gives a list of 384 numbers describing each tile, and gave the 16 most important summaries of those lists to the best XGBoost model (F plus history). Neither helped: +0.002 for DINO (interval −0.004 to +0.007) and −0.002 for MAE. This is the same result we found for our own U-Net and for SSL4EO, so the problem is not the type of network that reads the pictures: a county's landscape, however well it is described, says little about its outages that the county table and the outage history do not already say.

**A transformer that reads a whole storm (this one helped).** XGBoost predicts every county on its own, as if it were the only county in the storm. But a storm is one connected event. Whether a county is next door to the place where the strongest winds are forecast, how many fragile counties lie in the path together, and how large the threatened area is overall may all matter, and none of this is visible to a model that looks at one county at a time. So we built a transformer in which **every county in a storm is one item**, described by exactly the same honest information as XGBoost uses (the forecast, the NHC wind chances, the county data, the soil moisture and the ordinary-day outage history) plus its position relative to the centre of the forecast threat. Through three layers of attention, every county looks at every other county of the same storm before the network predicts its share of customers without power. In one version, each county also gets a small CNN's reading of a 96 km map of the forecast winds around it, so the network sees the shape of the forecast storm nearby, not just the value at the county itself.

We trained it in exactly the same leave-one-storm-out way as everything else: for each of the 46 storms, the network was trained on the other 45, and 5 of those 45 were set aside to decide when to stop training, so the storm being predicted never influenced anything. Each prediction is the average of three networks started from different random numbers. As a fair comparison, we also trained the same network with attention switched off, so that each county sees only itself, which tells us whether looking at the other counties is what matters.

**On its own, the transformer roughly ties XGBoost** (ρ = 0.537 against 0.535, an interval of −0.018 to +0.022), with a slightly lower average error (MAE 0.082 against 0.085). That alone is notable, because every other neural network in this project did worse than XGBoost. But the useful result comes from **averaging the two models' predictions**, 50/50, which we decided on before looking at the results: the average ranks counties at **ρ = 0.552**, an improvement of **+0.018 (interval +0.008 to +0.028)**, and it lowers the average error by 0.0035 (interval 0.001 to 0.006). It is better than XGBoost alone for 34 of the 46 storms. Adding the forecast-wind-map CNN gives +0.019 (interval +0.009 to +0.031), and the version with the ViT satellite descriptions gives between +0.018 (DINO) and +0.022 (MAE). This is **the first time in the project that a neural network, and a computer-vision-style one, has made the best honest forecast clearly better**.

**Checking that it is real.** We were suspicious, for three reasons, so we checked three things.

*Is it just the effect of averaging two models?* Averaging two different models often helps a little by itself, because their mistakes partly cancel out. So we averaged XGBoost, in exactly the same way, with three second models that are not neural networks and see the same information: XGBoost with other random numbers, XGBoost with deeper trees, and a different kind of tree model ("extremely randomised trees"). These give only +0.003, −0.001 and +0.006. The transformer average beats the best of them by +0.013 (interval +0.002 to +0.026). So most of the gain is not simply from averaging; the transformer is seeing the data in a genuinely different way from tree models.

*Is it luck in the random starting numbers?* We retrained the transformer and the version with the wind map from completely new random numbers. The new versions give +0.019 and +0.020, essentially the same, and win for 35 and 36 of the 46 storms.

*Is it attention, or just being a neural network?* The same network with attention switched off, averaged with XGBoost, gives +0.014 (interval +0.003 to +0.025). So a large part of the gain comes from having a neural network next to the trees at all. Attention adds about +0.004 to +0.006 on top of that, and it wins in 29 of the 46 storms, but this extra part is within the noise (intervals −0.002 to +0.009 and −0.001 to +0.012), so with 46 storms we cannot prove that counties looking at each other is what helps. The wind-map CNN (+0.002) and the ViT descriptions (+0.000 for DINO, +0.005 for MAE) are also within the noise when compared with the plain transformer.

| Honest model (all include F + ordinary-day history) | Ranking skill (ρ) | Average error (MAE) | Change in ρ vs XGBoost (95% interval) | Storms better |
|---|---|---|---|---|
| XGBoost (best model so far) | 0.535 | 0.0849 | | |
| XGBoost + ViT satellite descriptions (DINO / MAE) | 0.536 / 0.533 | | +0.002 / −0.002 | |
| Storm transformer on its own | 0.537 | 0.0818 | +0.002 (−0.018 to +0.022) | 23 |
| *Controls: XGBoost averaged with* other seeds / deeper XGBoost / randomised trees | 0.538 / 0.534 / 0.541 | 0.084–0.085 | +0.003 / −0.001 / +0.006 | 30 / 25 / 28 |
| XGBoost averaged with the same network *without attention* | 0.549 | 0.0814 | +0.014 (+0.003 to +0.025) | 32 |
| **XGBoost averaged with the storm transformer** | **0.552** | **0.0814** | **+0.018 (+0.008 to +0.028)** | 34 |
| the same, new random seeds | 0.554 | 0.0814 | +0.019 (+0.010 to +0.030) | 35 |
| XGBoost averaged with transformer + forecast-wind-map CNN | 0.554 | 0.0811 | +0.019 (+0.009 to +0.031) | 32 |
| the same, new random seeds | 0.555 | 0.0808 | +0.020 (+0.010 to +0.031) | 36 |
| XGBoost averaged with transformer + ViT (DINO / MAE) | 0.553 / 0.557 | 0.082 / 0.083 | +0.018 / +0.022 | 38 / 35 |

Figure 20 shows the same thing as a picture. On the left, the tree-model averages cluster around zero and the transformer averages sit clearly to the right. On the right, each dot is a storm, and most dots sit just above the line: the improvement is small but spread over many storms, rather than coming from one or two lucky ones.

![The storm transformer averaged with XGBoost](../figures/cnn/20_transformer.png)

**What this tells us, and how big it is.** The gain is real but modest: +0.02 in ranking skill, about a quarter of what the outage history gave (+0.079), and a 4% reduction in the average error. Because we tried several versions, the fairest headline is the simplest one, decided in advance: **XGBoost averaged with the plain storm transformer, ρ ≈ 0.55**, which makes it the new best honest model. The more elaborate versions (wind maps, ViT) are not clearly better than the plain one. The honest interpretation is that a neural network that reads the whole storm at once makes different, partly independent mistakes from XGBoost's, so the average of the two is better than either. Whether the *attention* itself, counties looking at their neighbours, is what does the work cannot be settled with 46 storms; it points the right way in most storms, and more storms (the derechos and nor'easters of Section 10) would be the way to find out.

### 7.11 Three changes that improved the honest forecast: a weather model's gusts, simulated forecast errors, and a sharper history

After the transformer, we went back to the question of what limits the honest forecast, and tried about forty more ideas in one long run. Every one of them, with its numbers, is recorded in `cnn/EXPERIMENTS_LOG.md`. Most did nothing. Three helped, and each of them passed a check that does not depend on luck in the 46 storms. This section explains those three.

**A second score: does the model flag the right counties?** Ranking skill (ρ) asks whether the model puts all the counties of a storm in the right order, including the many where almost nothing happens, and it penalises swapping two counties that were both badly hit. For a utility, the more direct question is whether the counties the model points at are the ones that really lose power. So alongside ρ and MAE, this section uses two more scores, both for the question "will more than 20% of this county's customers be out?" (about one county in six). The first is the **AUC** from Section 8.5: pick one county that was hit and one that was not, and the AUC is the chance that the model gave the hit one the higher prediction (0.5 is guessing, 1 is perfect). The second we call the **hit rate**: let the model flag exactly as many counties as were truly hit, over all 46 storms together, and ask what share of the flagged counties really were hit. Random flagging would score 16%.

**Change 1: a gust forecast from a global weather model.** Everything honest we had about the storm so far came from the National Hurricane Center: a forecast track, a forecast strength, and the wind probabilities calculated from them. That describes the storm as a moving point with a size. A global weather model does something different: it simulates the whole atmosphere, so its forecast includes how the storm's wind spreads out over land, how it interacts with weather fronts and mountains, and how far inland it stays strong. We used NOAA's global ensemble model, called **GEFS**, and took its *control run* (the single run started from the best estimate of the current weather). For each storm we took the latest run that had started at least six hours before the honest advisory, and read off, for every county, the strongest gust it forecast over the next five days, the strongest gust in the neighbouring grid cells, how many hours of gusts over 15, 20 and 25 metres per second it forecast (that is roughly 34, 45 and 56 mph), and when the strongest gust was forecast.

On its own, this raised ranking skill from 0.535 to 0.554 (+0.020, interval +0.005 to +0.035) and the hit rate from 47% to 55%. We did three things to make sure it is real:

- *A placebo.* We shuffled the GEFS numbers between the counties of each storm, so the model still gets the same columns with the same values but attached to the wrong counties. The gain disappeared completely (ρ 0.535, exactly as before). So the improvement comes from where GEFS says the gusts will be, not from having extra inputs.
- *Two separate periods.* The gain is the same size for the 2016–2019 storms (+0.023) and the 2020–2025 storms (+0.022).
- *Other lead times.* Added to a model that already has the other two changes, it raises ranking skill at the 36-, 24- and 12-hour lead times of Section 7.5 (by +0.019, +0.011 and +0.016). At 48 and 72 hours it makes no difference to the ranking (−0.001 and −0.004), which makes sense: a gust forecast for a particular county three or more days ahead is too uncertain to add much.

There are two things to be upfront about. First, for 2016–2019 the GEFS forecasts come from a **reforecast**: NOAA re-ran today's version of the model on past dates. Nothing after the forecast's start time goes into it, so it is a genuine forecast, and it is what a tool built today would have for the next storm; but it is not what forecasters actually had on their screens in those years. The fact that the gain is just as large for 2020–2025, where we use the forecasts that really were issued at the time, suggests that this is not what drives the result. Second, the public archives we could reach have no GEFS forecast for eight storms between January and September 2020 (Bertha, Cristobal, Fay, Hanna, Isaias, Laura, Sally and Beta). Those storms are still scored, with the GEFS inputs left empty.

Why did this work when the earlier attempts to add forecast weather did not? The ensemble tracks of Section 7.8 and the wind radii we also tried are all summaries of *where the centre of the storm goes*, which the model already knew from the NHC. The HRRR forecast of Section 7.1 is a real wind field, but it stopped at about landfall. The GEFS gust field runs for five days and covers the inland counties.

**Change 2: teaching the model the true relationship, then averaging over what the forecast might be wrong about.** This grew out of the suggestion to use Monte Carlo simulation (drawing many random scenarios and averaging over them) to make the model robust to forecast noise. We tried it three ways, and it matters which one:

- *Adding simulated noise to the training data* (twenty slightly wrong forecasts for every training storm) made the model **worse** (ρ −0.018). It teaches the model to distrust the track without teaching it anything new.
- *Summarising the simulated tracks as extra inputs* did nothing measurable. The NHC wind probabilities are already exactly that kind of summary.
- *Training on the truth and simulating at prediction time* worked. For the past storms we train on, we know where each storm really went, so the model can learn the clean relationship between a storm's real path and the outages it caused. That is allowed, because those storms are in the past. For the new storm we only have the forecast, so we draw 200 plausible tracks around it, each one shifted and strengthened or weakened by a random amount typical of a real forecast error at that lead time, ask the model for a prediction on each, and average the 200 predictions.

The reason the third way is better is that it splits one hard problem into two easier ones. "How do outages depend on the real storm?" is learned from clean data, and "how wrong might this forecast be?" is answered from the forecast centre's long record of its own errors rather than from only 46 storms. We measured those errors ourselves from the official forecasts of our storms (about 50 nautical miles of track error at 36 hours, growing to about 200 at five days).

On its own this raised ρ from 0.535 to 0.547 and lowered the MAE from 0.085 to 0.081. The gain in ρ at 36 hours is small enough that its interval just touches zero (−0.001 to +0.025), so what makes it convincing is that it repeats: ρ rose at **every one of the five lead times** (by between +0.001 and +0.017), the AUC rose at all five (by +0.011 to +0.026), and 28 to 32 of the 46 storms were ranked better each time. It also gave the same answer when we drew a completely new set of random tracks, and it also improved the storm transformer when we trained that the same way (0.537 to 0.551).

**Change 3: a sharper outage history.** Section 7.8 summarised each county's ordinary-day outages over the two years before a storm. We added ten more summaries of the same record: how the county fares on the days when its whole state has the most outages (which are mostly bad-weather days), how long its outages tend to last, and its averages over the last 90 days, the last year and all earlier years. This helps a little: the error falls by about 0.002 and the AUC rises by about 0.01, while ranking skill barely moves. It costs nothing to keep.

**Putting them together.**

| Honest model (report rule: one advisory, about 36 h before landfall) | Ranking skill (ρ) | Average error (MAE) | AUC | Hit rate |
|---|---|---|---|---|
| XGBoost with outage history (Section 7.8) | 0.535 | 0.0849 | 0.808 | 47% |
| XGBoost averaged with the storm transformer (Section 7.10) | 0.550 | 0.0813 | 0.839 | 52% |
| XGBoost with all three changes | 0.570 | 0.0761 | 0.856 | 55% |
| **That model averaged with two storm transformers that have the same inputs** | **0.579** | **0.0747** | **0.874** | **59%** |

Compared with the best model of Section 7.10, the last row is better by +0.029 in ρ (interval +0.015 to +0.041), has an 8% lower average error, and is better in 35 of the 46 storms. In concrete terms, it catches 964 of the 1,739 county-storm cases with a severe outage, where XGBoost alone caught 817. Most of the extra catches are in exactly the storms that the earlier model handled worst: Helene (143 instead of 90 of its 255 hit counties), Irma (135 instead of 92 of 162), Matthew (45 instead of 15 of 103) and Zeta (99 instead of 66 of 140), all storms that did much of their damage far from where they came ashore. Two storms got worse: Michael, and Isaias, which is one of the eight storms without a GEFS forecast. Ian is still missed, because 36 hours ahead every forecast, the NHC's and the weather model's alike, had it going to Tampa.

Figure 21 shows the old best XGBoost and the new single XGBoost model at each lead time. The new model is ahead on all four scores at all five lead times, and its 36-hour forecast is about as good as the old model's 12-hour forecast.

![Old and new honest models at each lead time](../figures/cnn/21_overnight.png)

**A different question: 36 hours before the storm reaches each county.** The report's rule gives every county the forecast issued 36 hours before *landfall*. For a county that the storm only reaches a day or two after landfall, that is really a 60-to-90-hour forecast. We also built a version in which each county uses the latest advisory that still put the storm at least 36 hours away from *that county*. With everything else the same, that version scores ρ 0.593 and a hit rate of 61%. But be careful with this number: it is better mainly because inland counties are forecast from closer in (a median of 34 hours of real notice, against 50 under the report's rule). When we gave it 48 hours of notice per county, to match the report's rule on average, its ranking skill was no better than the report's rule (0.538 against 0.535; this comparison was made before the gust forecast was added to either), although it still made a smaller error and flagged hit counties somewhat better. So it is a legitimate and arguably more natural product for a utility, but it answers a different question, and its numbers must not be compared directly with the rest of this report.

**What did not help.** Training a yes/no classifier directly instead of thresholding the outage prediction; changing XGBoost's settings; giving the model the county's position, the time of year, or summaries of neighbouring counties; the NHC's forecast wind radii; how the forecast changed between advisories; ten extra weak storms; the spread of five GEFS ensemble members; forecast rainfall; and, on the computer-vision side, a CNN that reads a 400 km map of the forecast gusts around each county instead of only the gust at the county itself (ρ −0.001). The lesson is the same as in the rest of the report: what moved the forecast was new information about the storm (the gust field) and a more careful treatment of forecast uncertainty, not a cleverer model.

**A caution: counting customers rather than counties.** All of the scores above treat every county alike, whether it has five thousand customers or a million. If we instead ask the question a utility's logistics team would ask, "if we send crews to the fifth of counties where the model expects the most customers out, what share of the customers who really lose power are there?", the answer barely changes: 68.9% for the new blend against 68.1% for the blend of Section 7.10 (a perfect forecast would reach 80%, and simply picking the biggest counties reaches 60%). The reason is that outages counted in customers are dominated by a few very large counties, which every model already puts near the top simply because they are large. The new inputs mainly improve which of the many smaller counties are flagged. So the fair summary is that the model has become clearly better at saying *which counties* will be hit, and only slightly better at saying *where most of the affected customers* will be.

**How far there is still to go.** If the new XGBoost model is allowed to cheat and is given the storm's real track, it reaches ρ 0.61 and a hit rate of 62%; given the weather that really happened as well, 0.65 and 71%. The honest version of that same model is at 0.57 and 55%, and the honest blend at 0.58 and 59%. So roughly half of the distance between the old honest model and a perfect track forecast has been closed. What remains is the part that no 36-hour forecast contains, plus everything about the local grid that our data cannot see.

## 8. Why the model under-predicts the worst outages, and what we can do about it

### 8.1 What is going on

Every model we built predicts far too little for the worst-hit counties. For counties where more than 20% of customers really lost power (on average 53% of them did), the honest model predicted only about 12% on average. There are two reasons, and both are worth understanding.

The first reason is how the model was trained. Outage shares are extremely lopsided, with most counties near zero and a few near 100%, so we trained the model on the logarithm of the outage share, which squashes that range into something more even. A side effect is that a model trained this way aims for the *typical* outcome (the median) rather than the *average* outcome (the mean). When the true outcomes for similar-looking counties range from 5% to 80%, the typical value is much lower than the average, so the predictions come out low.

The second reason is uncertainty. Thirty-six hours ahead, the model genuinely does not know whether a county will be in the eyewall or 50 km away from it. When it is unsure, the safest guess in terms of average error is a middle value, which is too low for the counties that end up getting hit hard. This is not a bug: it is what happens when you ask for one number about an uncertain future.

### 8.2 The three fixes we tested, including your "convex" idea

You asked whether we could make the relationship between predicted and actual outages curve upward ("convex") rather than straight. That is exactly the right instinct, and the first fix below does it.

1. **Recalibration with a learned curve.** After the model is trained, we fit a curve that converts its raw predictions into calibrated ones. The method is called **isotonic regression**, which is a fancy name for "find the best curve that only ever goes up". It is allowed to bend however the data say it should, so if the model's predictions of 25% really correspond to actual outages of 40%, the curve learns to push 25% up to 40%. To stay honest, the curve is learned only from the training storms (we split the 45 training storms into five groups, predict each group with a model trained on the other four, and fit the curve to those predictions), so the held-out storm never influences it.
2. **Training on the real scale instead of the logarithm**, so that the model aims for the average outcome rather than the typical one.
3. **Weighting severe counties more heavily** during training, so that mistakes on them count for more.

### 8.3 What happened

![Calibration](../figures/cnn/05_calibration.png)

Figure 5 shows the result. Each dot is a group of counties with similar predictions; if a dot sits on the dashed line, those predictions were right on average. The original honest model's dots sit well above the line at the top end, which is the under-prediction. The recalibrated model and the raw-scale model sit almost on the line, and their predictions for severe counties roughly double, from 12% to 22–23%.

But there is a catch, and it is an important lesson. Both of those fixes make the MAE worse (from 0.086 to 0.109 for recalibration, and to 0.098 for the raw-scale model), and the ranking skill barely changes. This happens because the error score and the calibration are asking for different things. To be right on average for a group of counties, the model has to predict higher for all of them, including the many that end up with tiny outages, and those small counties then each add a bit of error. Weighting severe counties sits in between: a smaller improvement in calibration (17% instead of 12% for severe counties) with almost no change in MAE.

### 8.4 What we recommend

There is no single number that is both "right on average" and "smallest typical error" when the future is uncertain, so the honest answer is to **give the utility two numbers rather than one**. The recalibrated prediction tells them how many outages to expect in total across a group of counties, which is what they need for ordering trucks and crews, while the ranking tells them which counties to prioritise. Even better, the next step for the group is to predict a **range** rather than a single number, for example "there is a 1 in 10 chance this county loses more than 60% of its customers". A method called **quantile regression** does exactly that, and it is the natural way to show the utility the risk of a severe outage without distorting the typical prediction.

### 8.5 We tried the recommendation, and it works

Because the recommendation above is cheap to test, we built two honest models that give a risk rather than a single number, using exactly the same information as the best honest model and the same leave-one-storm-out test.

The first predicts **the chance that a county has a severe outage** (more than 20% of customers out). It is scored with a number called the **AUC**, which is the chance that, if you pick one county that really had a severe outage and one that did not, the model gave the severe one the higher chance. Guessing gives an AUC of 0.5 and perfection gives 1. Our honest model gets **0.79**, both overall and on average storm by storm. Just as importantly, its chances mean what they say in the middle of the range: of the counties given a chance between 20% and 50%, about the same share really did turn out severe (left panel of Figure 14). It is a little too cautious at the low end and a little too confident at the very top, which a recalibration curve could fix.

The second predicts **a "bad case" value**, the 90th percentile: a number the outage should stay below nine times out of ten. Across all counties the real outage went above it 12% of the time, close to the 10% it should, so it is honest about its own uncertainty. And for the counties that really were hit hard, it gave an average warning of **45%**, against an actual average of 53%, while the single-number prediction had given them only 12% (right panel of Figure 14). In other words, the information to warn about severe outages was there all along; asking the model for one number was hiding it.

![Risk outputs](../figures/cnn/14_risk_outputs.png)

Figure 16 shows what this risk view would have looked like on a map for the four example storms, next to which counties really did have severe outages. For Ida and Michael, the areas the model marked as high risk line up well with what happened. For Ian, the high-risk area sits around Tampa, where the forecast track pointed, rather than further south where the storm came ashore; and for Helene, the model marks the right coastal region but gives far too little risk to the mountains of Georgia and the Carolinas. These are the same two lessons as before (the forecast track matters most, and inland extremes are rare in the training data), but seeing them as a utility would see them makes it clear how the tool would be used and where a human forecaster would still need to step in.

![Risk maps](../figures/cnn/16_risk_maps.png)

## 9. Where to get up-to-date versions of the county data later

Several of our county facts are single snapshots: the utility information is from 2020, the social vulnerability index is from 2020, the power-line map is from today, and the tree height map is from around 2018 to 2020. Using a 2020 snapshot for a 2017 storm means, for example, that the model is told about a utility merger or a power line that may not have existed yet. For now that is a small issue, but if the group wants to fix it later, these are the places to look, along with what each one gives you.

| What we use now | Problem | Where to get a version for each year |
|---|---|---|
| EIA-861 utility data, 2020 | one year only | The Energy Information Administration publishes the same survey **every year from 2001 to 2024**. Older years are at `https://www.eia.gov/electricity/data/eia861/archive/zip/f861YYYY.zip` (replace YYYY with the year), and the newest year is at `https://www.eia.gov/electricity/data/eia861/zip/f8612024.zip`. For each storm, use the file from the year before it. The reliability scores (SAIDI and SAIFI) are in each year's file too. |
| CDC Social Vulnerability Index, 2020 | one year only | The CDC releases the index for **2000, 2010, 2014, 2016, 2018, 2020 and 2022** at `https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html`. Use the most recent release before each storm. |
| Housing details (mobile homes, age of buildings) | taken from the 2020 index | The Census Bureau's **American Community Survey** has these every year for every county. Its web interface now asks for a free key, which you can get in a minute at `https://api.census.gov/data/key_signup.html`. |
| HIFLD transmission lines | only today's map | HIFLD only offers the current map. For older years the most practical source is **OpenStreetMap's editing history**, which can be queried "as of" a past date through the free *ohsome* service at `https://api.ohsome.org`. Power lines are not mapped equally well everywhere in OpenStreetMap, so check coverage in your states first. |
| Meta canopy height, about 2018–2020 | one snapshot | The US Forest Service publishes **NLCD Tree Canopy Cover every year from 2011 to 2023** at 30 m resolution at `https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/`. Google's **Dynamic World** provides a land-cover map for every Sentinel-2 image since 2015 through Earth Engine. And our own U-Net can redraw a tree map from each storm's own pre-storm satellite image, which is one of the main reasons for building it. |
| Population | already yearly | The Census population estimates we use are already yearly, so nothing needs to change. |

## 10. What to tell the group, in short

1. We rebuilt the project so that every prediction uses only what was known about 36 hours before landfall, because a forecasting tool that peeks at the answer is useless in practice. Doing that honestly costs almost a fifth of the ranking skill we used to report.
2. The most useful extra data, by far, is information about the county and its utility: who runs the grid, how reliable it normally is, how vulnerable the housing and population are, and how close it is to the coast. It improves honest ranking skill from 0.38 to about 0.46.
3. We trained a CNN completely from scratch, by first teaching it to draw land cover and tree height from Sentinel-2 images (on counties it never saw, it gets 88% of land-cover pixels right and estimates tree height to within 2.5 metres on average). Its descriptions of the landscape are sensible, but they do not measurably improve outage forecasts, and neither do the descriptions from a much larger pretrained model (SSL4EO). When we turned the U-Net's drawings into plain measures (tree cover, tree height, buildings near trees) and multiplied them by the forecast wind, the forecast still did not improve, but one real pattern did appear: in the windiest counties, those with taller trees lost about 1.3 times more power than the model predicted (Section 7.7).
4. A second CNN that looks at maps of the forecast storm around each county does worse than XGBoost when used honestly, and cannot be told apart from the simple honest baseline, because the forecast maps carry little new information and 46 storms are too few to teach it more. With the real weather it does well, which tells us that better weather forecasts would directly improve outage forecasts.
5. Honest skill is limited mainly by errors in the storm forecast: storms whose forecast track was off by 75 to 125 km (Ian, Helene, Matthew, Sally) are where the model loses most.
6. All single-number models under-predict the worst outages. Recalibrating with an upward-bending curve fixes the average, at the cost of a higher typical error. Predicting a risk works much better: an honest "chance of a severe outage" separates severe from non-severe counties with an AUC of 0.79, and an honest 90th-percentile "bad case" warns the worst-hit counties at 45% on average (they really lost 53%), against 12% from the single-number model.
7. Honest skill rises steadily as landfall approaches, from ρ = 0.42 three days ahead to 0.50 twelve hours ahead, and the county data helps by about the same amount at every lead time.
8. Each county's own record of outages on ordinary days, taken from EAGLE-I for the two years before each storm, is the most useful addition after the county data: it raises honest ranking skill from 0.456 to 0.535, and the gain mostly survives in states where EAGLE-I's coverage is nearly complete (Section 7.8). Ensemble forecasts and whole-county tree maps along roads did not help.
9. NASA's night-light pictures give outage maps for every storm at a 3 km scale, about 27 times as many labels as the county table; they agree well with EAGLE-I for big windy storms (0.33 to 0.55) and poorly for small or flood-driven ones. A CNN trained on them learns, from the forecast alone, where lights are more likely to go out, but it does not improve the county forecast, even when trained only on trustworthy storms or combined with forecast storm size, because the 36-hour forecast does not contain neighbourhood-level detail (Section 7.9).
10. The most promising next steps are: adding more storm-like events (derechos, nor'easters, ice storms) to get more than 46 independent experiments, which would help every model and especially the tree and night-light ideas, because falling trees are the main cause of outages in those events too; replacing the 2020 snapshots with yearly data (Section 9); and, if finer honest inputs become available (high-resolution wind forecasts that reach far inland, or maps of the distribution lines), using the night-light labels to train a CNN on them. Ensemble forecasts, which we expected to help, did not (Section 7.8).
11. Transformers helped where CNNs did not. Pretrained vision transformers (ViTs) describe the satellite images no more usefully than CNNs did, but a *storm transformer*, which treats each county of a storm as one item and lets every county look at every other before predicting, roughly ties XGBoost on its own and, averaged 50/50 with XGBoost, gives the best honest model so far: ρ ≈ 0.55 instead of 0.535, better for 34 to 36 of the 46 storms, and it holds up with new random seeds. Averaging XGBoost with other tree models gains almost nothing (at most +0.006), so the transformer genuinely adds something; how much of that is due to attention itself, rather than to being a neural network, cannot be settled with 46 storms (Section 7.10).
12. Three more changes improved the honest forecast again (Section 7.11): a gust forecast from NOAA's global weather model (GEFS), training on each past storm's real track and then averaging the prediction over 200 simulated forecast errors, and a sharper outage history. Together with the storm transformers they give ρ ≈ 0.58 (from 0.55), an 8% lower error, and a hit rate of 59% (from 52%): of the counties flagged as likely to lose more than 20% of their customers, 59% really do. The gust forecast passes a placebo test and helps from 36 hours inward; the simulation helps a little at all five lead times. Caveats: the 2016–2019 gust forecasts are a reforecast (today's model re-run on past dates), and eight 2020 storms have none. About forty other ideas were tried and did nothing; all are in `cnn/EXPERIMENTS_LOG.md`.

## 11. Limitations to be upfront about

- Only 46 storms are available, and a handful of big storms (Helene, Michael, Irma, Ian) dominate the severe outages, so every number above has real uncertainty, which is why we always show the 95% intervals.
- The main results use one forecast, issued about 36 hours ahead. Section 7.5 shows how skill changes at other lead times, but the satellite images, CNNs and risk models were only tested at 36 hours.
- Satellite images were taken once per county, before that county's first storm, so they do not show changes between storms (for example, trees cleared after an earlier hurricane).
- The CNN test that used satellite descriptions (Section 6.4) used the first version of the U-Net, trained before all tree-height answers were ready; the XGBoost tests use the second, complete version.
- The county data are 2020 snapshots, as discussed in Section 9.
- EAGLE-I's county totals are themselves imperfect, especially before 2017, and a few counties have unreliable customer counts.
- The weather-model gust forecasts of Section 7.11 come from a reforecast for 2016–2019 (today's model re-run on past dates) and are missing for eight storms of January to September 2020; the real 2020 forecasts exist in NCAR's Research Data Archive, which needs a free account.
- Section 7.11 reports the best of about forty ideas tried on the same 46 storms. The three that are kept each passed a separate check, but the size of the final gain is probably a little optimistic.

## 12. Glossary

- **AUC (area under the ROC curve):** for a model that gives chances, the probability that a randomly picked real case (here, a severe county) gets a higher chance than a randomly picked non-case; 0.5 is guessing, 1 is perfect.
- **Best track (HURDAT2):** the hurricane centre's after-the-season reconstruction of where a storm went and how strong it was. Using it for prediction is cheating.
- **CNN (convolutional neural network):** a neural network that reads images by sliding small pattern detectors over them.
- **Encoder / decoder:** the part of a U-Net that compresses an image into a summary, and the part that expands the summary back into a map.
- **Epoch:** one full pass of training over all the training examples.
- **Forecast advisory:** the official NHC forecast, issued every six hours (sometimes every three), with the forecast track and strength.
- **HRRR:** a high-resolution US weather model. Its analyses describe the weather that actually happened; its soil moisture at forecast time is honest to use.
- **IoU (intersection over union):** for one land-cover class, the pixels that are both truly that class and predicted as it, divided by the pixels that are either; 1 is perfect.
- **Isotonic regression:** fitting the best curve that only ever goes up; we use it to recalibrate predictions.
- **Leave-one-storm-out:** testing each storm with a model trained only on the other storms.
- **MAE (mean absolute error):** the average size of the prediction mistakes; smaller is better.
- **Pretext task:** a practice task with free answers that teaches a network useful skills before it is used for the real task.
- **Quantile regression:** predicting a range (for example the 10th and 90th percentile outcome) instead of one number.
- **Sentinel-2:** a pair of European satellites that photograph the Earth every few days at 10 m resolution in 13 colours, including several the human eye cannot see.
- **Spearman ρ:** how well the model puts counties in the right order; 1 is perfect, 0 is random.
- **U-Net:** a CNN shape that turns an image into a same-size map, used here to draw land cover and tree height.
- **Weights:** the adjustable numbers inside a neural network that training tunes.

## 13. Where everything is

| What | Where |
|---|---|
| This report and the figures | `cnn/REPORT.md`, `figures/cnn/` |
| Rebuilding the outage table from EAGLE-I | `cnn/build_table.py` |
| Satellite tiles and their labels | `cnn/s2_tiles.py`, `cnn/pretext_labels.py` |
| Honest forecast features and forecast maps | `cnn/forecast_features.py` |
| Real-weather maps (after the fact) | `cnn/hrrr_maps.py` |
| Utility, vulnerability, grid, coast and elevation data | `cnn/extra_data.py` |
| U-Net training and tile descriptions | `cnn/train_pretext.py`, `cnn/embed_tiles.py` |
| Storm-map CNN | `cnn/train_storm_cnn.py` |
| Every model comparison | `cnn/evaluate.py` → `data/processed/cnn/eval_summary.csv` |
| Honest HRRR weather forecasts | `cnn/hrrr_forecast_maps.py` |
| Chance of a severe outage and the 90th-percentile range | `cnn/risk_models.py` → `data/processed/cnn/risk_summary.json` |
| Skill at different lead times | `cnn/forecast_features.py --lead H`, then `cnn/lead_time.py` → `data/processed/cnn/lead_time.csv` |
| Plain land measures, land × wind, and the check on the model's mistakes | `cnn/land_features.py` → `data/processed/cnn/land_eval_summary.csv`, `land_residuals.csv` |
| Ordinary-day outage history | `cnn/history_features.py` → `data/processed/cnn/history_eval_summary.csv` |
| Trees along roads (USFS canopy + Census roads) | `cnn/roadside_canopy.py` → `data/processed/cnn/canopy_eval_summary.csv` |
| Ensemble forecasts from the NHC a-decks | `cnn/ensemble_features.py` → `data/processed/cnn/ensemble_eval_summary.csv` |
| Night-light outage labels from NASA Black Marble | `cnn/nightlights.py` → `data/processed/cnn/nightlights/nl_validation.csv` |
| Learning from night lights (cell XGBoost, CNN, county tests, interactions) | `cnn/nightlight_model.py`, `cnn/nightlight_cnn.py`, `cnn/run_nightlights.sh` → `data/processed/cnn/nightlights/county_eval_summary.csv`, `interact_eval_*.csv` |
| Vision transformers (ViT) for the satellite tiles | `cnn/embed_tiles.py` → `data/processed/cnn/emb_vit_dino.npz`, `emb_vit_mae.npz`, `data/processed/cnn/transformer/xgb_vit_summary.csv` |
| Storm transformer (counties as items, with attention) | `cnn/storm_transformer.py`, `cnn/run_transformers.sh` → `data/processed/cnn/transformer/summary.csv` |
| Averaging XGBoost with other models, as a control | `cnn/blend_controls.py` → `data/processed/cnn/transformer/controls_summary.csv` |
| Everything tried in the overnight run, with numbers | `cnn/EXPERIMENTS_LOG.md`; scores in `data/processed/cnn/lab/results.csv` |
| Shared scoring harness (ρ, MAE, AUC, hit rate, intervals) | `cnn/lab.py` |
| GEFS and GFS gust forecasts | `cnn/gefs_features.py`, `cnn/gfs_features.py` → `data/processed/cnn/gefs_storm_county.parquet` |
| Simulated forecast errors (Monte Carlo) | `cnn/mc_tracks.py`, `cnn/mc_rolling.py` |
| Sharper outage history | `cnn/history2_features.py` |
| Storm transformer trained on the true track with simulated tracks | `cnn/transformer_mc.py` |
| Lead time per county | `cnn/rolling_features.py` |
| Figure 21 | `cnn/figures_overnight.py` |
| Figures | `cnn/figures.py` |
| The unattended overnight runs | `cnn/run_overnight.sh`, `cnn/run_overnight2.sh`, `cnn/run_overnight3.sh` (with `cnn/watchdog.sh` restarting stalled downloads); log in `data/processed/cnn/overnight.log` |
