# Module 4 — Feature Selection

# Question:

RFE’s 8 columns come close to matching (or beating) the RMSE you saw in Module 3 with the 8 hand-picked DEFAULT_COLUMNS — an algorithm rediscovered, on its own, roughly what a human chose by inspection. Why does SelectKBest do noticeably worse here despite also picking 8 columns? What does this tell you about when a univariate method is enough, and when it is not? Cite one concrete number from your own run showing why the all-features model should not be trusted.

Compared to RFE's mean RMSE of 27.63, SelectKBest's mean RMSE of 32.84 shows that it evaluates each feature independently. It selected four nearly identical `solar_azimuth_angle`, spending 4 features on the same information. During RFE, redundant columns contribute little if an equivalent feature is in the dataset.

SelectKBest works well when features are mostly independent. Here, many features contain similar information, so RFE performs better by removing redundant ones.

The all-features model is unreliable because its mean RMSE was 3995.03, compared with 27.63 for RFE. This shows that adding more features can make the model much worse when they are highly correlated.
