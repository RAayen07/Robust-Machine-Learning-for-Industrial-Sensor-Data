import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import numpy as np

FEATURES = ["spindle_speed", "wear"]
TARGET = "stability_limit"
RF_PARAMS = {"n_estimators": 100, "random_state": 42}


def train_source_model(df_a: pd.DataFrame) -> RandomForestRegressor:
    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(df_a[FEATURES].to_numpy(), df_a[TARGET].to_numpy())
    return model


def predict_source_only(source_model, X_test):
    return source_model.predict(X_test)


def predict_offset(source_model, X_target, y_target, X_test):
    residuals = y_target - source_model.predict(X_target)
    offset = residuals.mean()
    return source_model.predict(X_test) + offset


def predict_correction(source_model, X_target, y_target, X_test):
    residuals = y_target - source_model.predict(X_target)
    correction_model = RandomForestRegressor(**RF_PARAMS)
    correction_model.fit(X_target, residuals)
    return source_model.predict(X_test) + correction_model.predict(X_test)


def predict_target_only(X_target, y_target, X_test):
    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(X_target, y_target)
    return model.predict(X_test)


def predict_joint(X_source, y_source, X_target, y_target, X_test):
    X_all = np.concatenate([X_source, X_target])
    y_all = np.concatenate([y_source, y_target])
    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(X_all, y_all)
    return model.predict(X_test)