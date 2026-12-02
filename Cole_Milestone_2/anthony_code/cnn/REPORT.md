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
3. We trained a CNN completely from scratch, by first teaching it to draw land cover and tree height from Sentinel-2 images (on counties it never saw, it gets 88% of land-cover pixels right and estimates tree height to within 2.5 metres on average). Its descriptions of the landscape are sensible, but they do not measurably improve outage forecasts, and neither do the descriptions from a much larger pretrained model (SSL4EO).
4. A second CNN that looks at maps of the forecast storm around each county does worse than XGBoost when used honestly, and cannot be told apart from the simple honest baseline, because the forecast maps carry little new information and 46 storms are too few to teach it more. With the real weather it does well, which tells us that better weather forecasts would directly improve outage forecasts.
5. Honest skill is limited mainly by errors in the storm forecast: storms whose forecast track was off by 75 to 125 km (Ian, Helene, Matthew, Sally) are where the model loses most.
6. All single-number models under-predict the worst outages. Recalibrating with an upward-bending curve fixes the average, at the cost of a higher typical error. Predicting a risk works much better: an honest "chance of a severe outage" separates severe from non-severe counties with an AUC of 0.79, and an honest 90th-percentile "bad case" warns the worst-hit counties at 45% on average (they really lost 53%), against 12% from the single-number model.
7. Honest skill rises steadily as landfall approaches, from ρ = 0.42 three days ahead to 0.50 twelve hours ahead, and the county data helps by about the same amount at every lead time.
8. The most promising next steps are: adding more storm-like events (derechos, nor'easters, ice storms) to get more than 46 independent experiments; using forecasts that spread the prediction over the range of possible tracks; and replacing the 2020 snapshots with yearly data (Section 9).

## 11. Limitations to be upfront about

- Only 46 storms are available, and a handful of big storms (Helene, Michael, Irma, Ian) dominate the severe outages, so every number above has real uncertainty, which is why we always show the 95% intervals.
- The main results use one forecast, issued about 36 hours ahead. Section 7.5 shows how skill changes at other lead times, but the satellite images, CNNs and risk models were only tested at 36 hours.
- Satellite images were taken once per county, before that county's first storm, so they do not show changes between storms (for example, trees cleared after an earlier hurricane).
- The CNN test that used satellite descriptions (Section 6.4) used the first version of the U-Net, trained before all tree-height answers were ready; the XGBoost tests use the second, complete version.
- The county data are 2020 snapshots, as discussed in Section 9.
- EAGLE-I's county totals are themselves imperfect, especially before 2017, and a few counties have unreliable customer counts.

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
| Figures | `cnn/figures.py` |
| The unattended overnight runs | `cnn/run_overnight.sh`, `cnn/run_overnight2.sh`, `cnn/run_overnight3.sh` (with `cnn/watchdog.sh` restarting stalled downloads); log in `data/processed/cnn/overnight.log` |
