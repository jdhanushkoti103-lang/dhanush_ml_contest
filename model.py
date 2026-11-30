import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def to_num(col):
    s = col.astype(str).str.lower()
    for ch in ["$", "mw", "units", ","]:
        s = s.str.replace(ch, "", regex=False)
    return pd.to_numeric(s.str.strip(), errors="coerce")


def to_cat(col):
    s = col.astype(str).str.strip().str.lower()
    return s.replace({"nan": "missing", "none": "missing", "null": "missing", "": "missing"})


GV_COLS = [
    "ambient_temp_c", "relative_humidity_pct", "solar_irradiance_wm2",
    "industrial_activity_index", "voltage_kv", "power_factor",
    "hour_of_day", "is_weekend",
]

PS_COLS = [
    "txn_amount_usd", "txn_velocity_1h", "txn_velocity_24h",
    "geo_distance_km", "device_trust_score", "ip_proxy_risk_index",
    "account_age_days", "failed_auth_attempts", "is_cross_border",
]

SS_COLS = [
    "annual_spend_usd", "purchase_frequency_yr", "avg_basket_size_usd",
    "days_since_last_order", "discount_affinity_pct", "return_rate_pct",
    "app_session_mins_wk",
]


def grab_nums(X, cols):
    df = pd.DataFrame(index=X.index)
    for c in cols:
        df[c] = to_num(X[c]) if c in X.columns else np.nan
    return df


def train_gridvolt(X_train, y_train):
    y = to_num(y_train)
    mask = y.notna()
    X_sub = X_train.loc[mask]

    num_imp = SimpleImputer(strategy="median").fit(grab_nums(X_sub, GV_COLS))
    zone = to_cat(X_sub["substation_zone"]) if "substation_zone" in X_sub.columns else pd.Series("missing", index=X_sub.index)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(pd.DataFrame({"zone": zone}))

    x1 = pd.DataFrame(num_imp.transform(grab_nums(X_sub, GV_COLS)), columns=GV_COLS, index=X_sub.index)
    x2 = pd.DataFrame(ohe.transform(pd.DataFrame({"zone": zone}, index=X_sub.index)),
                      columns=ohe.get_feature_names_out(["zone"]), index=X_sub.index)
    X_p = pd.concat([x1, x2], axis=1)

    m = HistGradientBoostingRegressor(max_depth=6, random_state=42)
    m.fit(X_p, y.loc[mask].to_numpy(dtype=float))
    return {"m": m, "num_imp": num_imp, "ohe": ohe}


def predict_gridvolt(model, X_test):
    zone = to_cat(X_test["substation_zone"]) if "substation_zone" in X_test.columns else pd.Series("missing", index=X_test.index)
    x1 = pd.DataFrame(model["num_imp"].transform(grab_nums(X_test, GV_COLS)), columns=GV_COLS, index=X_test.index)
    x2 = pd.DataFrame(model["ohe"].transform(pd.DataFrame({"zone": zone}, index=X_test.index)),
                      columns=model["ohe"].get_feature_names_out(["zone"]), index=X_test.index)
    preds = model["m"].predict(pd.concat([x1, x2], axis=1))
    return np.asarray(preds, dtype=float).ravel()


def train_payshield(X_train, y_train):
    y = to_num(y_train)
    mask = y.notna()
    X_sub = X_train.loc[mask]

    num_imp = SimpleImputer(strategy="median").fit(grab_nums(X_sub, PS_COLS))
    cat = to_cat(X_sub["merchant_category"]) if "merchant_category" in X_sub.columns else pd.Series("missing", index=X_sub.index)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(pd.DataFrame({"cat": cat}))

    x1 = pd.DataFrame(num_imp.transform(grab_nums(X_sub, PS_COLS)), columns=PS_COLS, index=X_sub.index)
    x2 = pd.DataFrame(ohe.transform(pd.DataFrame({"cat": cat}, index=X_sub.index)),
                      columns=ohe.get_feature_names_out(["cat"]), index=X_sub.index)

    y_bin = (y.loc[mask].to_numpy(dtype=float) > 0.5).astype(int)
    m = HistGradientBoostingClassifier(max_depth=6, class_weight="balanced", random_state=42)
    m.fit(pd.concat([x1, x2], axis=1), y_bin)
    return {"m": m, "num_imp": num_imp, "ohe": ohe}


def predict_payshield(model, X_test):
    cat = to_cat(X_test["merchant_category"]) if "merchant_category" in X_test.columns else pd.Series("missing", index=X_test.index)
    x1 = pd.DataFrame(model["num_imp"].transform(grab_nums(X_test, PS_COLS)), columns=PS_COLS, index=X_test.index)
    x2 = pd.DataFrame(model["ohe"].transform(pd.DataFrame({"cat": cat}, index=X_test.index)),
                      columns=model["ohe"].get_feature_names_out(["cat"]), index=X_test.index)
    out = model["m"].predict(pd.concat([x1, x2], axis=1))
    return np.asarray(out, dtype=int).ravel()


def train_shopsphere(X_train):
    num_imp = SimpleImputer(strategy="median").fit(grab_nums(X_train, SS_COLS))
    scaler = StandardScaler().fit(num_imp.transform(grab_nums(X_train, SS_COLS)))
    km = KMeans(n_clusters=5, n_init=10, random_state=42)
    km.fit(scaler.transform(num_imp.transform(grab_nums(X_train, SS_COLS))))
    return {"km": km, "num_imp": num_imp, "scaler": scaler}


def predict_shopsphere(model, X_test):
    x_sc = model["scaler"].transform(model["num_imp"].transform(grab_nums(X_test, SS_COLS)))
    return np.asarray(model["km"].predict(x_sc), dtype=int).ravel()


if __name__ == "__main__":
    gv = pd.read_csv("gridvolt_substation_load.csv", low_memory=False)
    m1 = train_gridvolt(gv.drop(columns=["peak_load_mw"]).iloc[:200], gv["peak_load_mw"].iloc[:200])
    print("GV:", np.round(predict_gridvolt(m1, gv.drop(columns=["peak_load_mw"]).iloc[200:205]), 2))

    ps = pd.read_csv("payshield_transaction_risk.csv", low_memory=False)
    m2 = train_payshield(ps.drop(columns=["risk_flag"]).iloc[:400], ps["risk_flag"].iloc[:400])
    print("PS:", predict_payshield(m2, ps.drop(columns=["risk_flag"]).iloc[400:410]))

    ss = pd.read_csv("shopsphere_shopper_profiles.csv", low_memory=False)
    m3 = train_shopsphere(ss.iloc[:200])
    print("SS:", predict_shopsphere(m3, ss.iloc[200:210]))