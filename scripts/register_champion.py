"""Register two versions of Module 7's pipeline and promote the better one to champion."""

from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline

from air_quality import data, features, registry
from air_quality.transformers import AirQualityCleaner

ALL_CITIES = ["Kampala", "Nairobi", "Lagos", "Bujumbura"]
EXCLUDED_RAW_COLUMNS = {"id", "site_id", "country", "month"}
MODEL_NAME = "air_quality_model"


def main() -> None:
    """
    Rebuild Module 7's chained Pipeline (AirQualityCleaner + RFE + a model)
    twice, once with LinearRegression and once with Ridge, register each as
    a new version of MODEL_NAME, and promote whichever one scores better on
    cross_val_score to the "champion" alias.
    """
    train_df, _ = data.load_datasets()

    scope_columns = [
        column
        for column in train_df.columns
        if column not in EXCLUDED_RAW_COLUMNS
    ]

    scoped = data.restrict_to_scope(
        train_df,
        ALL_CITIES,
        scope_columns,
    )
    enriched = features.add_temporal_features(scoped)

    y = enriched["pm2_5"]
    groups = enriched["city"]
    cv = GroupKFold(n_splits=groups.nunique())

    candidates = [
        ("LinearRegression", LinearRegression),
        ("Ridge", Ridge),
    ]

    results = []

    for model_name, model_class in candidates:
        pipeline = Pipeline([
            ("cleaner", AirQualityCleaner(missing_threshold=0.6)),
            (
                "selector",
                RFE(
                    estimator=model_class(),
                    n_features_to_select=8,
                ),
            ),
            ("model", model_class()),
        ])

        scores = -cross_val_score(
            pipeline,
            enriched,
            y,
            groups=groups,
            cv=cv,
            scoring="neg_root_mean_squared_error",
        )
        rmse_mean = float(scores.mean())

        pipeline.fit(enriched, y)
        version = registry.register_pipeline(
            pipeline,
            MODEL_NAME,
        )

        results.append(
            {
                "name": model_name,
                "rmse_mean": rmse_mean,
                "version": version,
            }
        )

    champion = min(results, key=lambda result: result["rmse_mean"])

    registry.promote_to_champion(
        MODEL_NAME,
        champion["version"],
    )

    for result in results:
        print(
            f"{result['name']}: "
            f"RMSE={result['rmse_mean']:.2f}, "
            f"version={result['version']}"
        )

    print(
        f"Champion: {champion['name']} "
        f"(version {champion['version']})"
    )





if __name__ == "__main__":
    main()
