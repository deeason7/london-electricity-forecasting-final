import numpy as np
import pandas as pd


HISTORY_COLUMNS = ["lag_1h", "lag_24h", "lag_168h", "rolling_mean_24h"]
CALENDAR_COLUMNS = ["hour", "weekday", "month", "is_weekend"]
CYCLIC_COLUMNS = [
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "month_sin", "month_cos"
]


def build_household_features(frame):
    """Construct hourly predictors for one household without filling readings."""
    required = ["household_id", "timestamp", "target_kwh"]
    data = frame.loc[:, required].copy()
    if data.empty:
        raise ValueError("A household needs at least one reading")
    if data.household_id.isna().any() or data.household_id.nunique() != 1:
        raise ValueError("Pass one household at a time")
    data["timestamp"] = pd.to_datetime(data.timestamp)
    if data.timestamp.isna().any() or data.timestamp.duplicated().any():
        raise ValueError("Timestamps must be present and unique")
    if not data.timestamp.eq(data.timestamp.dt.floor("h")).all():
        raise ValueError("Timestamps must fall on whole hours")
    values = data.target_kwh.to_numpy(dtype=np.float64)
    if not (np.isfinite(values) & (values >= 0)).all():
        raise ValueError("Readings must be finite and nonnegative")

    data = data.sort_values("timestamp").set_index("timestamp")
    clock = pd.date_range(data.index.min(), data.index.max(), freq="h")
    readings = data.target_kwh.reindex(clock).astype(np.float64)
    for hours in (1, 24, 168):
        data[f"lag_{hours}h"] = readings.shift(hours).reindex(data.index)
    data["rolling_mean_24h"] = (
        readings.shift(1).rolling(24, min_periods=24).mean().reindex(data.index)
    )

    data["hour"] = data.index.hour.astype("int8")
    data["weekday"] = data.index.day_of_week.astype("int8")
    data["month"] = data.index.month.astype("int8")
    data["is_weekend"] = (data.index.day_of_week >= 5).astype("int8")
    for name, period in (("hour", 24), ("weekday", 7), ("month", 12)):
        angle = 2 * np.pi * data[name] / period
        data[f"{name}_sin"] = np.sin(angle).astype("float32")
        data[f"{name}_cos"] = np.cos(angle).astype("float32")
    data["history_complete"] = data[HISTORY_COLUMNS].notna().all(axis=1)
    return data.reset_index().loc[:, required + HISTORY_COLUMNS + CALENDAR_COLUMNS
                                  + CYCLIC_COLUMNS + ["history_complete"]]
