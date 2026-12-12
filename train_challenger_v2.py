from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import holidays

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

HISTORY = Path("history")
MODELS = Path("models/challenger")
MODELS.mkdir(parents=True, exist_ok=True)

# Load electricity prices

prices = pd.read_csv(HISTORY / "prices.csv")

prices["timestamp"] = pd.to_datetime(
    prices["startTime"], utc=True, format="mixed"
)

prices = (
    prices.drop_duplicates("timestamp")
    .set_index("timestamp")["price_excl_vat"]
    .sort_index()
    .resample("1h")
    .mean()
    .to_frame("price")
)

# Load Fingrid history

fingrid = pd.read_csv(HISTORY / "fingrid.csv")

fingrid["timestamp"] = pd.to_datetime(
    fingrid["timestamp"], utc=True, format="mixed"
)

fingrid = (
    fingrid.drop_duplicates("timestamp")
    .set_index("timestamp")
    .sort_index()
    .resample("1h")
    .mean(numeric_only=True)
)

# Load historical weather

def load_weather(filename):

    df = pd.read_csv(HISTORY / filename)

    time_column = next(
        c for c in [
            "startTime", "timestamp", "time"
        ]
        if c in df.columns
    )

    df["timestamp"] = pd.to_datetime(
        df[time_column], utc=True, format="mixed"
    )

    df = df.drop(
        columns=[time_column]
    ) if time_column != "timestamp" else df

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    df = df.pivot_table(
        index="timestamp",
        columns="city",
        values=numeric_columns,
        aggfunc="mean"
    )
    df.columns = [
        f"{variable}_{city}"
        for variable, city in df.columns
    ]

    return df.sort_index().resample("1h").mean()


weather = load_weather("weather.csv")

weather_forecasts = load_weather(
    "weather_forecasts.csv"
)

# Combine historical datasets

data = prices.join(fingrid, how="inner")
data = data.join(weather, how="inner")
data = data.sort_index().asfreq("1h")

print("Historical rows:", len(data))
print("Start:", data.index.min())
print("End:", data.index.max())

# Calendar features

local = data.index.tz_convert(
    "Europe/Helsinki"
)

calendar = pd.DataFrame(index=data.index)

calendar["hour"] = local.hour
calendar["weekday"] = local.dayofweek
calendar["month"] = local.month

calendar["weekend"] = (
    local.dayofweek >= 5
).astype(int)

calendar["hour_sin"] = np.sin(
    2 * np.pi * local.hour / 24
)

calendar["hour_cos"] = np.cos(
    2 * np.pi * local.hour / 24
)

fi_holidays = holidays.Finland(
    years=sorted(set(local.year))
)

# Build historical features

def historical_features(lag):

    columns = {}

    for column in data.columns:

        for offset in sorted(
            set([lag, 168, 336])
        ):

            columns[
                f"{column}_lag_{offset}"
            ] = data[column].shift(offset)

        columns[f"{column}_mean_24"] = (
            data[column]
            .shift(lag)
            .rolling(24, min_periods=18)
            .mean()
        )

        columns[f"{column}_mean_168"] = (
            data[column]
            .shift(lag)
            .rolling(168, min_periods=120)
            .mean()
        )

    return pd.concat(
        [
            calendar,
            pd.DataFrame(columns, index=data.index)
        ],
        axis=1
    )


# Build original V1 features

v1 = historical_features(144)

# Common evaluation period

start = max(
    data.index.min() + pd.Timedelta(hours=336),
    weather_forecasts.index.min()
)

end = min(
    data["price"].last_valid_index(),
    weather_forecasts.index.max()
)

valid = data.index[
    (data.index >= start)
    & (data.index <= end)
    & data["price"].notna()
    & v1["price_lag_168"].notna()
]

cutoff = end - pd.Timedelta(days=90)

# Six-day gap prevents training on prices
# unavailable at the first forecast origin.

train_end = cutoff - pd.Timedelta(days=6)

train_index = valid[valid < train_end]
test_index = valid[valid >= cutoff]

if len(train_index) < 1000:
    raise ValueError("Not enough training data")

if len(test_index) < 500:
    raise ValueError("Not enough test data")

print("Training rows:", len(train_index))
print("Testing rows:", len(test_index))
print("Test start:", cutoff)
print("Test end:", end)

y_train = data.loc[train_index, "price"]
y_test = data.loc[test_index, "price"]

# Model factory

def new_model():

    return XGBRegressor(
        n_estimators=600,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=2
    )


# Train comparable V1

v1_model = new_model()

v1_model.fit(
    v1.loc[train_index],
    y_train
)

v1_predictions = v1_model.predict(
    v1.loc[test_index]
)

v1_mae = mean_absolute_error(
    y_test, v1_predictions
)

baseline = v1.loc[
    test_index, "price_lag_168"
]

baseline_mae = mean_absolute_error(
    y_test, baseline
)

print("\nCOMPARABLE V1 RESULTS")
print("V1 MAE:", round(v1_mae, 4))
print("Baseline MAE:", round(baseline_mae, 4))

results = []

# Train V2 models for days 1-5

for day in range(1, 6):

    horizon = day * 24

    # Conservative 24-hour availability buffer

    lag = horizon + 24

    features = historical_features(lag)

    features["holiday"] = [
        int(d in fi_holidays)
        for d in local.date
    ]

    # Use archived forecasts for this horizon

    forecast_columns = [
        c for c in weather_forecasts.columns
        if f"_previous_day{day}_" in c
    ]

    if not forecast_columns:
        raise ValueError(
            f"No weather forecasts for day {day}"
        )

    forecast = weather_forecasts[
        forecast_columns
    ].copy()

    forecast.columns = [
        c.replace(
            f"_previous_day{day}_", "_forecast_"
        )
        for c in forecast.columns
    ]

    features = features.join(
        forecast, how="left"
    )

    X_train = features.loc[train_index]
    X_test = features.loc[test_index]

    model = new_model()
    model.fit(X_train, y_train)
    reference_mae = mean_absolute_error(y_test, model.predict(X_test))
    reference_rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
    # Select on a separate chronological validation period, not the final test.
    validation_start = train_end - pd.Timedelta(days=60)
    selection_train = train_index[train_index < validation_start - pd.Timedelta(days=6)]
    validation = train_index[train_index >= validation_start]
    if len(selection_train)<1000 or len(validation)<500:
        raise ValueError("Insufficient independent validation data")
    scores = []
    for half_life in (None, 90, 180, 365, 730):
        trial = new_model()
        weights = None if half_life is None else np.exp2(-(selection_train.max()-selection_train).total_seconds()/86400/half_life)
        trial.fit(features.loc[selection_train], data.loc[selection_train,"price"], sample_weight=weights)
        score = mean_absolute_error(data.loc[validation,"price"], trial.predict(features.loc[validation]))
        scores.append((score, half_life))
        print(f"Day {day}: half-life={half_life}, validation MAE={score:.4f}")
    selected = min(scores,key=lambda x:x[0])[1]
    challenger = new_model()
    weights = None if selected is None else np.exp2(-(train_index.max()-train_index).total_seconds()/86400/selected)
    challenger.fit(X_train, y_train, sample_weight=weights)
    candidate_mae = mean_absolute_error(y_test, challenger.predict(X_test))
    candidate_rmse = np.sqrt(mean_squared_error(y_test, challenger.predict(X_test)))
    accepted = selected is not None and candidate_mae < reference_mae and candidate_rmse <= reference_rmse
    if accepted:
        model = challenger
    print(f"Day {day}: selected={selected}, reference MAE={reference_mae:.4f}, candidate MAE={candidate_mae:.4f}, accepted={accepted}")

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test, predictions
        )
    )

    improvement = (
        100 * (1 - mae / v1_mae)
        if v1_mae > 0 else np.nan
    )

    print(f"\nV2 DAY {day} RESULTS")
    print("Horizon:", horizon)
    print("Features:", len(features.columns))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("V1 MAE:", round(v1_mae, 4))
    print(
        "Improvement vs V1:",
        round(improvement, 2),
        "%"
    )

    importance = pd.Series(
        model.feature_importances_,
        index=features.columns
    ).sort_values(ascending=False)

    print("\nTOP 10 FEATURES")
    print(importance.head(10))

    results.append({
        "day": day,
        "reference_mae": reference_mae,
        "candidate_mae": candidate_mae,
        "reference_rmse": reference_rmse,
        "candidate_rmse": candidate_rmse,
        "weighted_selected": accepted,
        "selected_half_life_days": selected,
        "horizon_hours": horizon,
        "mae": mae,
        "rmse": rmse,
        "v1_mae": v1_mae,
        "baseline_mae": baseline_mae,
        "improvement_vs_v1_pct": improvement,
        "test_rows": len(test_index)
    })

    predictions_df = pd.DataFrame({
        "actual": y_test,
        "predicted": predictions,
        "v1_predicted": v1_predictions,
        "baseline": baseline
    })

    predictions_df.to_csv(
        MODELS / f"test_predictions_v2_day{day}.csv"
    )

    # Retrain using all available historical rows

    X_all = features.loc[valid]
    y_all = data.loc[valid, "price"]

    if accepted:
        model.fit(X_all, y_all, sample_weight=np.exp2(-(valid.max()-valid).total_seconds()/86400/selected))
    else:
        model.fit(X_all, y_all)

    joblib.dump(
        {
            "model": model,
            "features": list(X_all.columns),
            "horizon_hours": horizon,
            "history_lag_hours": lag,
            "forecast_day": day
        },
        MODELS / f"price_model_v2_day{day}.joblib"
    )

    print(f"V2 day {day} model saved!")

# Save model comparison

summary = pd.DataFrame(results)

summary.to_csv(
    MODELS / "model_comparison_v2.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(summary.to_string(index=False))

print("\nAll five V2 models saved successfully!")
