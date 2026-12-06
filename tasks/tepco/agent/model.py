"""Predict one day's peak electricity demand (GW) in the Tokyo area."""
import numpy as np
import pandas as pd


def fit(history):
    """history: every day the model knows when the month's first day is predicted (date,
    temp_max_forecast, temp_min_forecast, temp_mean_forecast, holiday, peak). Its newest day
    is two days before that first day. Return anything predict() needs."""
    return None


def predict(state, history, today):
    """today: {"date": Timestamp, "temp_max_forecast": float, "temp_min_forecast": float,
    "temp_mean_forecast": float, "holiday": bool}. history: every day up to two days before
    today. Return the predicted peak in GW."""
    return history["peak"].tail(7).mean()
