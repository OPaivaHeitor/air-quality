# Module 5 — Hyperparameter Tuning

Question: Compare four numbers: the untuned XGBRegressor, the worst combination in the grid, the best combination, and Module 4’s LinearRegression on the same 8 columns. Was it worth introducing a more complex model here? What does the gap between the best and worst combination tell you about why tuning matters, independently of which model you picked?

| -                      | RMSE Value |
| ---------------------- | ---------- |
| Untuned XGBoost        | 31.88      |
| Worst grid combination | 31.07      |
| Best grid combination  | 27.57      |
| Linear regression      | 27.63      |

The tuned XGBoost model was only slightly better than linear regression (27.57 vs 27.63), so the extra complexity was probably not worthwhile. The difference between best and worst combinations of hyperparameters for XGBoost showcases that hyperparemeters can really affect performance.
