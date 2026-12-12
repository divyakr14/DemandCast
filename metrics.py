import numpy as np


def wmape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / max(np.abs(y).sum(), 1e-9))


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def pinball(y, yq, q) -> float:
    d = np.asarray(y, float) - np.asarray(yq, float)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def report(y, yhat) -> dict:
    return {"mae": round(mae(y, yhat), 3), "rmse": round(rmse(y, yhat), 3), "wmape": round(wmape(y, yhat), 4)}
