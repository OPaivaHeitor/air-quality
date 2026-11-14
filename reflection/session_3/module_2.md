# Module 2 — Advanced Cleaning

## Question:

Why does dropping high-missing columns have to happen before the per-city fill, not after? What would columns_above_missing_threshold report if you ran it on already-filled data instead? And why threshold 0.7 specifically — what would change with a lower threshold, like 0.5?

The threshold is intended to measure the quality of the original data. Filling the data means our sparse columns now look complete.
The 0.7 threshold is an arbitrary choice, changing it to 0.5 would drop other columns that have usable data (only 50% missing compared to 70%)
