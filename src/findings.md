## 8. Findings and conclusion

**Review point 1: common dataset.**
All work is benchmarked on the City of Chicago *Crimes - 2001 to Present* dataset (`ijzp-q8t2`), which has latitude and longitude for every incident.
Galbrun et al. (2016) and Biswas et al. (2021) both cite this exact dataset link. Bose et al. (2026) use the same City of Chicago "Crimes - 2001 to Present" dataset (their Section 3.1).

**Review point 2: distances instead of 0/1.**
* On Chicago with place features only, replacing the 0/1 "within 500 m" flags with distances in km raises ROC-AUC for every model:
  - LR 0.714 → 0.731
  - RF 0.701 → 0.747
  - XGB 0.705 → 0.746
  - MLP 0.705 → 0.735
  - 1D-CNN 0.693 → 0.720

  Adding multi-scale ring counts raises it further (XGB 0.777).
* When lat/long and the 2023 crime history are also given, the history dominates and the gain from distances is smaller (XGB 0.805 → 0.813).
* On our own mid-review dataset, distances perform about the same as the 10 one-hot columns. For example, LR macro-F1 is 0.645 for both, and the 1D-CNN goes from 0.644 to 0.657 with distances plus lat/long. In that dataset the place category alone explains 44 % of the variance of the safety score, so the one-hot columns already carried much of the information.

**Review point 3: MLP and 1D-CNN vs LR, RF and XGB.**
* On the full Chicago feature set, the ranking by macro-F1 is:
  - XGB 0.626 (AUC 0.814)
  - RF 0.622
  - LR 0.616
  - MLP 0.602
  - 1D-CNN 0.596
* This matches the literature: gradient-boosted trees lead on tabular crime data, and neural nets come close.
* The MLP has the highest Risky recall (0.74–0.76), which matters for a safety app.
* After grid search, XGBoost (depth 8, learning rate 0.03) reaches macro-F1 0.627.
* A Risky threshold of τ = 0.30 lifts XGBoost's Risky recall from 0.64 to 0.76, with Risky precision dropping from 0.55 to 0.49.

**Bengaluru transfer and routing.**
* **Exposure effect.** Raw Chicago counts rise wherever people gather: near police, transit, 24×7 places and main roads, and in the evening rather than at 3 AM. So the ML layer is used only to rank streets within a time slot. The level at each hour comes from our Bengaluru survey of 153 places (night 61.7 vs afternoon 67.1).
* **Street-level scoring.** Every road segment is scored at its own location (45,940 street points).
* **Routing cost.** The cost uses each street's relative risk at that hour.
* **Majestic → Koramangala at 3 AM:** the green route is 12.6 km with safety 64.5, against 8.75 km and 58.2 for the shortest. That is +3.8 km for +6.3 safety points.
* **Over 60 random trips (3–12 km):**
  - β = 4 re-routes 90 % of trips, for +5.7 % distance and +2.3 safety points on average.
  - β = 16 gives +10.7 % distance and +2.9 points.
* **Kernel bandwidth.** A smaller bandwidth (h = 0.3 km) gives larger gains (+3.8 points) because it keeps more local contrast.

**Objective check: small extra distance and total exposure.**
The app takes a maximum detour (default +20 %) and offers two ranking rules. We ran 30 random trips with a +20 % limit:
* **Ranked by safety per km:** 93 % of trips get a safer route, at +9–10 % distance for +2.5–2.9 safety points. Total exposure (Σ length × risk) changes by +0.8 to +3.2 %, because the route is longer.
* **Ranked by total exposure:** 60–67 % of trips get a better route than the shortest, at only +2–2.5 % distance. Total exposure falls by 1.6–2.7 %, with +1.5–1.9 safety points.

The "lowest total exposure" option therefore meets the objective as worded: less exposure to risk for a small extra distance.

**Limitations.**
* The model is trained in Chicago and transferred to Bengaluru, and there is no Bengaluru incident data to validate it against. The ML layer correlates negatively with our survey score (ρ = −0.17), which is the exposure effect above.
* OpenStreetMap coverage differs between the two cities.
* Some Chicago sexual-offence locations are redacted for privacy.
* The road graph is the drive network. Walking routes use it without one-way restrictions.

**Next steps.**
* Request Safecity (India) data to validate on Bengaluru incidents.
* Add a footfall or exposure measure, such as transit ridership by hour.
* Integrate the Google Maps Routes API.
