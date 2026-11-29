# Module 9 — Model Registry

# 1.

**Which model ended up as champion in your own run, LinearRegression or Ridge? Does that match what you found in Module 7’s own reflection question?**

The champion model ended up being the Ridge model, which matches what was observed in module 7: Ridge had an average RMSE of 30.62 after running register_champion for module 9 while the annotations on the module 7 reflection notebook lead to a similar average RMSE of 30.6125

# 2.

**If the code that loads this model for predictions hardcoded `models:/air_quality_model/2` — a fixed version number — instead of `models:/air_quality_model@champion`, what would break the next time a better model is registered? What does the alias indirection buy you that a version number alone does not?**

If we were to hardcode a fixed version in the prediction code, it would always load the same version X even if a better version was registered. That would require us to manually find every place that uses version X and manually update it.

By using an alias, the registry moves the champion alias to a new version when it's registered, allowing us to keep production code unchanged.
