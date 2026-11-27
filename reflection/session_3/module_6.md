# Module 6 — Experiment Tracking

Question: Sort the Runs table by rmse. Which combination won — does it match what Module 5 already told you? Would you have found that as quickly by rereading Module 5’s printed cv_results table? At roughly how many runs does “just re-run and read the terminal” stop being practical for you?

After sorting the table by rmse, we can see that the combination having max depth equal to 3 and learning rate equal to 0.05 has the best RMSE with a value of 27.56736210003571. If I were to look for that result by rereading the notebook, it would still be doable since our results table is rather small, but looking for that result through MLflow would still be faster when we take into consideration that no code has to be run in order to sort the runs table by a specific metric (like we did for RMSE in this case). The MLflow table also keeps a permanent record of our metrics and parameters.

Personally, manually re-reading the results was already problematic at the end of module 5. Finding which hyperparameter combinations had which results was hard before implementing MLflow.
