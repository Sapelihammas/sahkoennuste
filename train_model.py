from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

HISTORY = Path("history")
MODELS = Path("models")
MODELS.mkdir(exist_ok=True)

# Load price history

prices = pd.read_csv(HISTORY / "prices.csv")

prices["timestamp"] = pd.to_datetime(
    prices["startTime"], utc=True
)

prices = prices.drop_duplicates("timestamp")

prices = (
    prices.set_index("timestamp")["price_excl_vat"]
    .resample("1h")
    .mean()
    .to_frame("price")
)

# Load Fingrid history

fingrid = pd.read_csv(HISTORY / "fingrid.csv")

fingrid["timestamp"] = pd.to_datetime(
    fingrid["timestamp"], utc=True
)

fingrid = (
    fingrid.drop_duplicates("timestamp")
    .set_index("timestamp")
    .sort_index()
    .resample("1h")
    .mean(numeric_only=True)
)

# Load weather history

weather = pd.read_csv(HISTORY / "weather.csv")

weather["timestamp"] = pd.to_datetime(
    weather["startTime"], utc=True
)

weather = weather.drop(columns=["startTime"])

weather = weather.pivot_table(
    index="timestamp",
    columns="city",
    aggfunc="mean"
)

weather.columns = [
    f"{variable}_{city}"
    for variable, city in weather.columns
]

weather = weather.resample("1h").mean()

# Combine datasets

data = prices.join(fingrid, how="inner")
data = data.join(weather, how="inner")

data = data.sort_index().asfreq("1h")

print("Combined rows:", len(data))
print("Start:", data.index.min())
print("End:", data.index.max())

# Calendar features

local = data.index.tz_convert("Europe/Helsinki")

features = pd.DataFrame(index=data.index)

features["hour"] = local.hour
features["weekday"] = local.dayofweek
features["month"] = local.month
features["weekend"] = (
    local.dayofweek >= 5
).astype(int)

features["hour_sin"] = np.sin(
    2 * np.pi * local.hour / 24
)

features["hour_cos"] = np.cos(
    2 * np.pi * local.hour / 24
)

# Historical features
# Use only information available before
# the longest forecast horizon.

for column in data.columns:
    for lag in [144, 168, 336]:
        features[f"{column}_lag_{lag}"] = (
            data[column].shift(lag)
        )

    features[f"{column}_mean_24"] = (
        data[column].shift(144)
        .rolling(24, min_periods=18)
        .mean()
    )

    features[f"{column}_mean_168"] = (
        data[column].shift(144)
        .rolling(168, min_periods=120)
        .mean()
    )

features["target"] = data["price"]

features = features.iloc[336:]
features = features.dropna(
    subset=["target", "price_lag_168"]
)

# Chronological train/test split

cutoff = features.index.max() - pd.Timedelta(
    days=90
)

train = features.loc[features.index < cutoff]
test = features.loc[features.index >= cutoff]

if len(train) < 1000 or len(test) < 500:
    raise ValueError("Not enough historical data")

X_train = train.drop(columns=["target"])
y_train = train["target"]

X_test = test.drop(columns=["target"])
y_test = test["target"]

print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Features:", len(X_train.columns))

# Train XGBoost model

model = XGBRegressor(
    n_estimators=600,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=2
)

model.fit(X_train, y_train)

# Evaluate model

predictions = model.predict(X_test)

mae = mean_absolute_error(
    y_test, predictions
)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

baseline_mae = mean_absolute_error(
    y_test,
    X_test["price_lag_168"]
)

print("\nMODEL RESULTS")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("Baseline MAE:", round(baseline_mae, 4))

if baseline_mae > 0:
    improvement = (
        1 - mae / baseline_mae
    ) * 100

    print(
        "Improvement:",
        round(improvement, 2),
        "%"
    )

# Feature importance

importance = pd.Series(
    model.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

print("\nTOP 15 FEATURES")
print(importance.head(15))

# Save evaluation results

results = pd.DataFrame({
    "actual": y_test,
    "predicted": predictions,
    "baseline": X_test["price_lag_168"]
})

results.to_csv(
    MODELS / "test_predictions.csv"
)

# Retrain using all available history

X_all = features.drop(columns=["target"])
y_all = features["target"]

model.fit(X_all, y_all)

joblib.dump(
    {
        "model": model,
        "features": list(X_all.columns)
    },
    MODELS / "price_model.joblib"
)

print("\nModel saved successfully!")
