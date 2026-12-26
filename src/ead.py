"""Exposure at default: the scheduled balance. Accrued interest and costs are
part of Freddie Mac's actual loss, so they sit in LGD, not here."""
import numpy as np


def scheduled_balance(upb, annual_rate_pct, months_left, months_ahead) -> np.ndarray:
    """Level-payment balance `months_ahead` months from now."""
    r = np.maximum(np.asarray(annual_rate_pct, float), 0.01) / 1200
    n = np.maximum(np.asarray(months_left, float), 1)
    m = np.minimum(months_ahead, n)
    g = (1 + r) ** n
    return np.asarray(upb, float) * (g - (1 + r) ** m) / (g - 1)
