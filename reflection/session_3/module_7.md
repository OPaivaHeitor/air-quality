# Module 7 — A Scikit-learn Transformer

Questions:

## 1.

**Suppose ColumnMeanImputer.fit computed its means from outside X — a global variable, a file — instead of from X itself. Would clone() still protect you against leakage between folds? Why or why not?**

When pulling data from a global variable or from a file means that such data would be shared by all cloned objects. clone()'s role in the pipeline is to ensure one fold's `self.means_` isn't reused by another fold. If `self.means_` itself was calculated dishonestly (in this case, through a file or global variable), it can't guarantee that.

In other words, when `fit(self, X, y=None)` is called, we expect X to be the training subset of the data. When we ignore X by doing `self.means_ = GLOBAL.mean()` instead of `self.means_ = X.mean()`, we defeat the purpose of our code by introducing the test data into `self.means_`.

## 2.

**Module 2’s missingness threshold and Module 4’s RFE selection are each computed once on the whole dataset, before any fold split happens. Why does that make them exactly the same structural problem as the badly written fit above?**

Because they are calculated on the whole of the dataset. Since both of those metrics have "seen" data that is supposed to be reserved for testing, that constitutes a data leakage problem.

## 3.

**Look at your own run’s results per fold, not just the mean — is every fold in the same range, or does one stand out? If one does, what is different about that fold’s training cities that could explain it?**

The folds aren't in the same range. The results that I had are:

- Kampala: RMSE 16.51
- Nairobi: RMSE 27.35
- Lagos: RMSE 57.54
- Bujumbura: RMSE 27.46

The much larger RMSE value observed in Lagos might be explained by the fact that the model trains on the other three cities, which have lower PM2.5 values and less variation than Lagos. Lagos being an outlier in comparison to the cities in which the model is trained on, it's challenging for it to generalize to this outlier city.

## 4.

**Try swapping the model for Ridge, both as RFE’s estimator and as the final model, and rerun: does anything change, and why might a regularized model behave differently here than a plain LinearRegression?**

Nothing seems to have changed, the results are largely the same with Ridge:

- Kampala: RMSE 15.51
- Nairobi: RMSE 26.03
- Lagos: RMSE 57.17
- Bujumbura: RMSE 23.74

A regularized model might behave differently because it would be less likely than LinearRegression to assign large coefficients to some features.
