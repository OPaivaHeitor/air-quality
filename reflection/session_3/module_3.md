# Module 3 — Robust Evaluation

## Question:

Which city has the highest RMSE when held out? Does the mean RMSE across all four folds match either of Session 2’s two numbers? What does a large std across folds tell you about how much you should trust a performance number computed from a single train/test pair, the way Session 2 did?

The city with the highest RMSE when held out is **Lagos** with an RMSE of 52.01 and the mean RMSE of 27.58 does not match either of session 2's results (24.6 for Kampala -> Nairobi and 15.2 for Nairobi -> Kampala).
A standard deviation of 14.71 across all cities is large relative to the mean, which indicates that performance still varies between cities, meaning that it should not be trusted alone as a reliable summary of generalization.
