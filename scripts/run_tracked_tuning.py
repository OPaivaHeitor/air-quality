"""Re-run Module 5's hyperparameter search and log every combination to MLflow."""

from sklearn.linear_model import LinearRegression

from air_quality import data, features, selection, tracking, tuning

ALL_CITIES = ["Kampala", "Nairobi", "Lagos", "Bujumbura"]
EXCLUDED_RAW_COLUMNS = {"id", "site_id", "country", "month"}


def main() -> None:
    """
    Rebuild Module 4's cleaned, RFE-selected dataset, rerun Module 5's
    tune_xgboost grid search, and log every grid point as its own MLflow run.
    """
    train_df, _ = data.load_datasets()
    SATELLITE_COLUMNS = [
        c for c in train_df.columns
        if c not in ("id", "site_id", "country", "month")
    ]
    scoped = data.restrict_to_scope(
        train_df,
        ALL_CITIES,
        SATELLITE_COLUMNS,
    )
    columns_to_drop = data.columns_above_missing_threshold(
        scoped,
        threshold=0.7,
    )
    reduced = data.drop_columns(scoped, columns_to_drop)
    fillable_columns = [
        c for c in reduced.columns
        if c not in ("city", "date")
    ]
    cleaned = data.fill_missing_by_city(reduced, fillable_columns)

    enriched = features.add_temporal_features(cleaned)
    feature_cols = features.feature_columns(enriched)

    rfe_selected = selection.select_features_rfe(
        LinearRegression(),
        enriched,
        feature_cols,
        n_features_to_select=8,
    )

    param_grid = {"max_depth": [3,5], "learning_rate": [0.05, 0.2]}
    tuning_result = tuning.tune_xgboost(enriched, rfe_selected, param_grid, groups_col="city")

    for combo in tuning_result["cv_results"]:
        params = combo["params"]
        run_name = (
            f"xgb_depth_{params['max_depth']}_"
            f"lr_{params['learning_rate']}"
        )

        tracking.log_run(
            run_name=run_name,
            params=params,
            metrics={
                "rmse": combo["rmse"],
                "mae": combo["mae"],
                "r2": combo["r2"],
            },
        )

    print(f"Logged {len(tuning_result['cv_results'])} runs to MLflow.")






if __name__ == "__main__":
    main()
