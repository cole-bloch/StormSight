"""Build m3_report_full.tex: m3_report.tex's results, plus problem setup, model details, paired tests and the U-Net section.

    .venv/bin/python M3/make_full_report.py        # needs results/*.csv and m3_report.tex; writes results/m3_paired_table.tex too
"""
from pathlib import Path

import pandas as pd

M3 = Path(__file__).resolve().parent
d = pd.read_csv(M3 / "results/m3_paired_diffs.csv").set_index(["lead", "joint", "minus", "metric"])


def cell(L, j, k, m):
    r = d.loc[(L, j, k, m)]
    s = f"{r['diff']:+.3f} {{\\scriptsize [{r.lo:+.3f}, {r.hi:+.3f}]}}"
    return r"\textbf{" + f"{r['diff']:+.3f}" + r"}" + s[len(f"{r['diff']:+.3f}"):] if r.excludes_zero else s


T = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
     r"\caption{Joint method minus a comparison method, with 95\% intervals from a paired storm bootstrap (the same 1{,}000 "
     r"resamples for every method). Bold: the interval excludes zero. Negative CRPS differences favor the joint method. "
     r"AUC differences are the same for (d) and (d$'$).}", r"\label{tab:paired}", r"\resizebox{\linewidth}{!}{%",
     r"\begin{tabular}{llccccc}", r"\toprule",
     r"& & & \multicolumn{2}{c}{(d) Median-matched} & \multicolumn{2}{c}{(d$'$) Expectile-matched} \\",
     r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Lead & Compared with & $\Delta$AUC & $\Delta$CRPS & $\Delta$Coverage & "
     r"$\Delta$CRPS & $\Delta$Coverage \\", r"\midrule"]
for i, L in enumerate([72, 48, 24, 12]):
    for j, (k, n) in enumerate([("qxgb", "Quantile XGBoost"), ("sim", "Mark simulation")]):
        T.append(f"{str(L) + ' h' if j == 0 else ''} & {n} & {cell(L, 'joint', k, 'auc')} & {cell(L, 'joint', k, 'crps')} & "
                 f"{cell(L, 'joint', k, 'cov80')} & {cell(L, 'joint_exp', k, 'crps')} & {cell(L, 'joint_exp', k, 'cov80')} \\\\")
    T.append(r"\midrule" if i < 3 else r"\bottomrule")
(M3 / "results/m3_paired_table.tex").write_text("\n".join(T + [r"\end{tabular}}", r"\end{table}"]) + "\n")

src = (M3 / "m3_report.tex").read_text()


def between(a, b):
    return src[src.index(a):src.index(b)]


head = src[:src.index(r"\section{Joint method")]
design = between(r"\section{Experimental design", r"\section{Preliminary results}")
results = between(r"\section{Preliminary results}", r"\section{Limitations and next steps}")
limits = src[src.index(r"\section{Limitations and next steps}"):]

intro = r"""
\begin{abstract}
We combine two Milestone 2 proposals into one forecast of hurricane power outages: Cole's XGBoost, which ranks counties well, and Mark's scenario simulation, which gives calibrated ranges and totals that add up across counties. On 11 held-out storms from 2022--2025, the planned combination keeps XGBoost's ranking and reaches 0.77--0.85 coverage of its 80\% county intervals, but its state totals are about 2.4 times too high. The cause is a mismatch: the asymmetric loss estimates an expectile, and the combination used it as a median. Matching the expectile instead repairs most of the totals and gives the lowest CRPS at 72, 48 and 24\,h, at the cost of county coverage 3--7 points below target. Without Helene, that version's coverage is 0.79--0.82 at every lead. Most differences between methods are within the noise of 8--11 storms. We also explain why the team's two U-Net models are not inputs yet.
\end{abstract}

\section{Problem}

For storm $s$ and county $c$, the label is the peak share of customers without power,
\begin{equation}
  y_{cs}=\min\Big(1,\ \tfrac{1}{N_c}\max_{t\in W_s} O_c(t)\Big)\in[0,1],
\end{equation}
where $O_c(t)$ is the number of customers out (EAGLE-I), $N_c$ the county's customer count and $W_s$ the storm's outage window. A pair is \emph{severe} when $y_{cs}\ge0.2$. At lead time $L\in\{72,48,24,12\}$\,h, a method may use only the forecasts issued at least $L$ hours before the county's reference time, plus county features known before the storm. Utilities need two things from such a forecast: which counties to send crews to first, and how many customers could be out in a whole state. The first is a ranking question and the second needs a joint distribution over counties, because county errors move together when the track shifts. No single Milestone 2 model did both well, which is why we combine two.

\section{The Milestone 2 components}

\textbf{Cole: XGBoost with an asymmetric loss (center, ranking, tiers).} One model per lead reads the latest advisory (25 forecast features and 4 flags: Holland-model winds on the forecast track, NHC wind-speed probabilities, rainfall and surge forecasts) and 28 static county features with 6 missing-value indicators. It minimizes
\begin{equation}
  \mathcal L=\tfrac1N\textstyle\sum_i \alpha^{\mathbf 1[\hat y_i<y_i]}(\hat y_i-y_i)^2,\qquad \alpha=2,
\end{equation}
so under-prediction costs twice as much as over-prediction. The minimizer is the $\tau$-expectile with $\tau=\alpha/(1+\alpha)=2/3$, a fact that turns out to matter in Section~\ref{sec:results}. Trees have depth 4, learning rate 0.03 and early stopping on the 2021 storms. The grid for $\alpha$ was compared on validation with the GRU; XGBoost with $\alpha=2$ was then selected by its 2021 validation AUC at 48\,h. Tiers are watch ($0.2\le\hat y<0.5$) and warning ($\hat y\ge0.5$).

\textbf{Mark: scenario simulation (spread, coherence, totals).} A \emph{forecast-error generator} perturbs the advisory's track, intensity and rain with errors fitted by maximum likelihood to past NHC errors on training storms; the fitted track error grows from 36\,km at 12\,h to 148\,km at 72\,h. Each of 50 perturbed storms is passed through the Holland wind model to give seven hazard inputs per county. A \emph{fragility network} (an ensemble of five $28\to64\to64$ networks, trained on best-track hazard for the 34 storms through 2021) then gives a hurdle-beta distribution
\begin{equation}
  p(y\mid\pi,\mu,\varphi)=\begin{cases}1-\pi & y\le10^{-3}\\ \pi\,\mathrm{Beta}(y;\mu\varphi,(1-\mu)\varphi) & y>10^{-3}\end{cases}
\end{equation}
in which a latent $u_s\sim\mathcal N(0,1)$, shared by all counties of a storm and fitted with an ELBO, shifts $\pi$ and $\mu$. Four draws per scenario give 200 draws per county. One draw is one consistent world, so customers out can be summed over counties within it.

\textbf{Anthony: gradient-boosted trees, imaging models and a storm transformer (context, not an input).} See Section~\ref{sec:unet}.

\section{The joint method}

The team's Milestone 2 results motivated the split of roles: XGBoost ranked counties better at 48--12\,h, while the simulation had better-calibrated intervals and could give totals. For county $i$ with draws $s_{i1},\dots,s_{i,200}$ and XGBoost forecast $\hat y_i$, all clipped to $[10^{-4},1-10^{-4}]$, every draw is moved by one county-specific amount $\delta_i$ on the logit scale,
\begin{equation}
  \logit(s'_{im}) = \logit(s_{im}) + \delta_i .
\end{equation}
Because $\delta_i$ does not depend on the draw $m$, each draw stays one coherent world. Counties are ranked, and tiers assigned, by $\hat y_i$. Intervals and totals come from the shifted draws. We compare two choices of $\delta_i$:
\begin{itemize}
  \item \textbf{(d) Median-matched, the planned method:} $\delta_i=\logit(\hat y_i)-\logit(\mathrm{median}_m\, s_{im})$.
  \item \textbf{(d$'$) Expectile-matched, added afterwards:} $\delta_i$ solves
  $\tau\sum_m(s'_{im}-\hat y_i)_+=(1-\tau)\sum_m(\hat y_i-s'_{im})_+$ with $\tau=2/3$, so that the quantity the loss estimates is the one that is matched. We added (d$'$) after seeing the test-set totals of (d). Its target follows from the loss and no parameter was tuned on test storms, but it should be read as a follow-up and not as a pre-planned comparison.
\end{itemize}
\begin{center}\small
\begin{tabular}{lll}
\toprule
Part of the joint forecast & Comes from & Member \\
\midrule
Ranking of counties, watch and warning tiers & XGBoost, $\alpha=2$ & Cole \\
Center of each county's distribution & XGBoost, $\alpha=2$ & Cole \\
Shape and width of each distribution & 200 simulated draws & Mark \\
Dependence between counties, state totals & shared scenarios and storm latent & Mark \\
Coverage, CRPS and total-coverage metrics & Milestone 2 evaluation & Mark \\
Severe-outage AUC, tier catch rate & Milestone 2 evaluation & Cole, Mark (AUC) \\
\bottomrule
\end{tabular}
\end{center}

\section{The team's U-Net models, and why they are not inputs yet}
\label{sec:unet}

Anthony built two U-Nets. We reviewed their reported results and did not retrain, run or re-evaluate either one for this milestone.

\textbf{Land-cover U-Net (Milestone 2).} It learns land cover and canopy height from 13{,}416 pre-storm Sentinel-2 tiles, classifying 88\% of held-out pixels correctly, with canopy height within 2.5\,m. Its encoder then describes each county for XGBoost. Table~\ref{tab:anthony} summarizes Anthony's leave-one-storm-out tests: the embeddings did not improve outage ranking. The largest gain came from each county's outage history on ordinary days, and blending XGBoost with a storm transformer gave the best honest model.

\begin{table}[t]
  \centering\small
  \caption{From Anthony's Milestone 2: mean within-storm Spearman $\bar\rho$ over 46 storms, leave-one-storm-out, 36\,h before landfall. The protocol, lead and metric differ from ours, so these numbers are \emph{not} comparable with Table~\ref{tab:m3}. The reference is the model each change was added to or replaced.}
  \label{tab:anthony}
  \begin{tabular}{lccl}
    \toprule
    Model & $\bar\rho$ & Change (95\% CI) & Reference \\
    \midrule
    XGBoost, forecast track + county covariates & 0.456 & & \\
    \quad + land-cover U-Net embeddings & 0.455 & $-0.000$ ($-0.013$, $+0.011$) & covariates \\
    \quad + SSL4EO embeddings & 0.464 & $+0.008$ ($-0.003$, $+0.019$) & covariates \\
    \quad + ordinary-day outage history & 0.535 & $+0.079$ ($+0.054$, $+0.108$) & covariates \\
    Storm-map CNN in place of XGBoost & 0.396 & $-0.059$ ($-0.084$, $-0.035$) & covariates \\
    Storm transformer + XGBoost blend & 0.552 & $+0.018$ ($+0.008$, $+0.028$) & history \\
    \bottomrule
  \end{tabular}
\end{table}

\textbf{Boundary-tracker U-Net (built after Milestone 2).} It reads three infrared satellite frames, three hours apart, and outlines the cloud shield and the 34, 50 and 64\,kt wind fields. On storms it never trained on, overlap (IoU) with the reference is 0.687 for the cloud shield and 0.336, 0.237 and 0.180 for the three wind fields, and its live track is on average 66\,km from the best track.

\textbf{What it shows on our holdout storms.} Figure~\ref{fig:boundary} shows Ian on 28 September 2022 at 03:00 UTC. In that frame the outlines overlap the reference by 0.85 (cloud shield), 0.64, 0.63 and 0.44 (34, 50 and 64\,kt), and the estimated center is 21\,km from the best track. Over all 36 of Ian's frames the mean overlaps are 0.80, 0.49, 0.55 and 0.41, and the mean track error is 31\,km, the smallest of our holdout storms. Table~\ref{tab:boundary} gives every holdout storm. The tracker does well on strong, organized hurricanes (Ian, Milton, Idalia) and poorly on weak or lopsided ones (Chantal, Harold, Ophelia, Nicole), whose 64\,kt fields it misses or which have none. These errors describe where the storm \emph{is}. They are not comparable with the error of a forecast made 46\,h earlier, such as the advisory that placed Ian about 110\,km too far north. The outlines use only the current and two earlier frames, the live track uses only frames up to that moment, and the one outside input is the storm's position in the first frame, which tells the tracker which cyclone to follow. The reference cloud shield is our own image-processing construction, and the reference wind fields come from HURDAT2 radii. An interactive viewer of all 46 storms is at \url{https://claude.ai/artifact/2p5W2fpEkKEAe5xmpDfbsG}.

\begin{figure}[t]
  \centering
  \includegraphics[width=0.62\linewidth]{figures/boundary_ian.png}
  \caption{Anthony's boundary tracker on Hurricane Ian, 28 September 2022, 03:00 UTC, from infrared images only. Solid: the model's cloud shield (blue) and 34 (yellow), 50 (orange) and 64\,kt (red) wind fields. Dashed white: the reference outlines. Green: the model's track; solid white: NOAA's best track.}
  \label{fig:boundary}
\end{figure}

\input{results/m3_boundary.tex}

\textbf{Why neither is used here.} (i) The land-cover embeddings showed no gain in Anthony's own test. (ii) The tracker describes the storm now and does not forecast, whereas our task is 12--72\,h ahead, and its inner wind fields are its weakest outputs. (iii) Its five folds split storms by group and not by year, so the model that draws a 2022--2025 storm trained on other 2022--2025 storms (the one that draws Ian trained on Helene, Idalia and Milton, among others); our temporal holdout would need a version trained only through 2021. (iv) The embeddings and the tracker's probability maps are not in the repository (only rendered outlines are), so using them means regenerating them first. A fair next test is whether wind areas drawn from the frames available at each advisory time improve XGBoost at 12 and 24\,h.

"""


extra = r"""
\section{Robustness and further analysis}
\label{sec:robust}

\textbf{Without Helene.} Helene 2024 holds about a third of the pairs and half of the severe pairs, so we rescored every method without it, with no retraining (Table~\ref{tab:nohelene}). Three conclusions hold up. The planned method (d) still fails on state totals (0.32--0.39). The joint method still has the higher AUC than the simulation at every lead, although the gap at 12\,h shrinks to under 0.01. And (d$'$) still has the lower or equal CRPS than (d) at every lead. One conclusion changes: the coverage of (d$'$) rises to 0.786, 0.785, 0.811 and 0.821, within about 2 points of the target at all four leads, while the simulation and (d) now cover too much at 48--12\,h (0.84--0.89). The under-coverage of (d$'$) is therefore mostly a Helene effect. State-total coverage of (d$'$) becomes 0.61, 0.82, 0.84 and 0.79.

\input{results/m3_no_helene.tex}

\textbf{Storm by storm.} Table~\ref{tab:perstorm} shows why no method wins everywhere. For Helene and Beryl, which were worse than forecast (mean $y$ of 0.27 and 0.22 against Cole's mean forecast of 0.21 and 0.11), the wide intervals of (d) help: it has the lowest CRPS, and (d$'$) misses many counties (coverage 0.63 and 0.49). For storms that were milder than forecast, such as Francine, Debby, Nicole and Ophelia, (d) is the worst of the four methods by CRPS. (d$'$) is best for Ian and Milton. Beryl is a case that Mark's Milestone 2 also flagged as a storm-level surprise: its outages far exceeded what its winds implied, and a method centered on a low forecast cannot anticipate it.

\input{results/m3_per_storm.tex}

\textbf{Whole-storm totals.} Mark's Milestone 2 reported totals per storm, so we repeat that test: does the total over all of a storm's counties fall in the 80\% interval? Over the 39 storm--lead cases the simulation covers 31 (79\%, the same as in Milestone 2), the planned joint method (d) only 15 (38\%, with the truth below the interval in 21 cases), and (d$'$) 33 (85\%). The median predicted total is 1.08, 2.30 and 0.93 times the observed one. Expectile matching thus keeps the coherent totals that the simulation was chosen for, and median matching destroys them. With 39 dependent cases, the difference between 79\% and 85\% is not evidence that (d$'$) is better than the simulation.

\textbf{Warning tiers.} Table~\ref{tab:tiers} gives the tiers that the joint method inherits from Cole's XGBoost. More than half of warning-tier pairs are truly severe at every lead (0.57--0.75). Watch and warning together catch more than half of the severe pairs at 48, 24 and 12\,h, but at 72\,h they miss 52\%. The tiers do not improve steadily toward landfall: at 12\,h more pairs reach warning (232 against 153 at 24\,h), yet 40\% of severe pairs are missed against 29\% at 24\,h, because fewer pairs are placed in watch.

\input{results/m3_tiers.tex}

\textbf{Reading the Ian example.} Figure~\ref{fig:ian} shows the same trade-off for one storm. At 48\,h the simulation covers 65\% of Ian's 201 counties, (d) 87\% and (d$'$) 76\%. (d) reaches its coverage with intervals that, for the highest-risk counties, span most of the range from 0 to 1 and so are of little use for staging crews. (d$'$) gives narrower ranges but misses several counties that lost much of their power.

\textbf{Which version we would carry forward.} We would use (d$'$). It has the lowest CRPS at three of four leads, keeps XGBoost's ranking and tiers, gives usable interval widths (0.32--0.35 against 0.56--0.62 for (d)) and keeps coherent totals. Its weaknesses are under-coverage when a storm is much worse than forecast and the fact that it was defined after seeing the test results of (d), so it needs a fresh test, such as leave-one-storm-out over all 46 storms, before we rely on it.

"""
head = head.replace(r"\usepackage{hyperref}", r"\usepackage[hidelinks]{hyperref}")
full = (head + intro + design
        + results.replace(r"\section{Preliminary results}", r"\section{Preliminary results}" + "\n" + r"\label{sec:results}")
        .replace(r"\textbf{The combination keeps the better ranking.}",
                 r"\input{results/m3_paired_table.tex}" + "\n\n" + r"\textbf{The combination keeps the better ranking.}")
        .replace("cannot separate this gain over the simulation from zero at any single lead.",
                 "cannot separate this gain over the simulation from zero at any single lead (Table~\\ref{tab:paired}). Against "
                 "quantile XGBoost the AUC gain is small (0.009--0.020) but excludes zero at 24 and 12\\,h.")
        + extra + limits)
(M3 / "m3_report_full.tex").write_text(full)
print("wrote m3_report_full.tex")
