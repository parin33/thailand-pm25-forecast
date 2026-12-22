"""Model definition and evaluation."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return mae, rmse


def make_model():
    return XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                        subsample=0.8, random_state=42)


def fit_change_model(data, features):
    """Learn tomorrow's change from today's PM2.5."""
    model = make_model()
    model.fit(data[features], data["target"] - data["pm25"])
    return model


def predict_next_day(model, X):
    """Add the predicted change back to today's PM2.5."""
    return X["pm25"].values + model.predict(X)