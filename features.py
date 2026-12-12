"""Project-specific feature engineering over a pandas DataFrame."""
import numpy as np
import pandas as pd

def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    d=frame.copy()
    if d.empty: return d
    d["fraud_score"] = (0.30*(d.amount.clip(0,3000)/3000) + 0.25*(d.txns_1h.clip(0,14)/14) + 0.20*d.country_mismatch + 0.20*d.device_mismatch + 0.05*(d.account_age_days < 30)).clip(0,1)
    d["risk_band"] = pd.cut(d.fraud_score, [-.001,.40,.70,1], labels=["low","medium","high"]).astype(str)
    return d
