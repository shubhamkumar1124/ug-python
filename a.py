import os
import math
import json
import random
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

RANGES = {
    "C_in_mgL": (100, 800),
    "Q_m3day": (0.1, 50.0),
    "bed_depth_m": (0.3, 1.0),
    "area_m2": (0.1, 5.0),
    "worm_density_no_m2": (0, 10000),
    "temp_C": (10, 35),
    "porosity": (0.35, 0.55),
}

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

K0_HR = 0.5
ALPHA_W = 0.00006
Q10 = 2.0

def compute_active_volume(depth_m, area_m2, porosity):
    return depth_m * area_m2 * porosity

def temperature_factor_q10(temp_C, ref_temp=20.0, q10=Q10):
    return q10 ** ((temp_C - ref_temp) / 10.0)

def apparent_rate_constant(k0_hr, worm_density, temp_C, alpha_w=ALPHA_W):
    return k0_hr * (1.0 + alpha_w * worm_density) * temperature_factor_q10(temp_C)

def compute_hrt_hours(volume_m3, flow_m3day):
    flow_m3hr = flow_m3day / 24.0
    return volume_m3 / flow_m3hr

def simulate_outlet_cod(c_in_mgL, k_hr, hrt_hr):
    return c_in_mgL * math.exp(-k_hr * hrt_hr)

def sample_uniform(name, n):
    low, high = RANGES[name]
    return np.random.uniform(low, high, size=n)

def generate_synthetic_dataset(n_samples=1200, noise_std_frac=0.06):
    C_in = sample_uniform("C_in_mgL", n_samples)
    Q = sample_uniform("Q_m3day", n_samples)
    depth = sample_uniform("bed_depth_m", n_samples)
    area = sample_uniform("area_m2", n_samples)
    worms = sample_uniform("worm_density_no_m2", n_samples)
    temp = sample_uniform("temp_C", n_samples)
    porosity = sample_uniform("porosity", n_samples)

    V_active = np.array([compute_active_volume(d, a, p) for d, a, p in zip(depth, area, porosity)])
    HRT = np.array([compute_hrt_hours(v, q) for v, q in zip(V_active, Q)])
    k_vals = np.array([apparent_rate_constant(K0_HR, w, t) for w, t in zip(worms, temp)])

    C_out = np.array([simulate_outlet_cod(ci, k, hrt) for ci, k, hrt in zip(C_in, k_vals, HRT)])
    noise = np.random.normal(0.0, noise_std_frac * np.maximum(C_out, 1.0))
    C_out_noisy = np.maximum(1.0, C_out + noise)

    df = pd.DataFrame({
        "C_in_mgL": C_in,
        "Q_m3day": Q,
        "bed_depth_m": depth,
        "area_m2": area,
        "porosity": porosity,
        "worm_density_no_m2": worms,
        "temp_C": temp,
        "V_active_m3": V_active,
        "HRT_hr": HRT,
        "k_hr": k_vals,
        "C_out_mgL": C_out_noisy,
    })

    df["removal_pct"] = 100.0 * (1.0 - df["C_out_mgL"] / df["C_in_mgL"])
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[(df["HRT_hr"] > 0) & (df["HRT_hr"] < 1e4)]
    df = df[df["C_out_mgL"] > 0]
    df = df.reset_index(drop=True)
    return df

def train_and_evaluate(df, target_column="C_out_mgL"):
    features = ["C_in_mgL", "Q_m3day", "bed_depth_m", "area_m2", "porosity", "worm_density_no_m2", "temp_C"]
    X = df[features].values
    y = df[target_column].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    rf = RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)

    results = {
        "RF_RMSE": math.sqrt(mean_squared_error(y_test, y_pred_rf)),
        "RF_MAE": mean_absolute_error(y_test, y_pred_rf),
        "RF_R2": r2_score(y_test, y_pred_rf),
        "LR_RMSE": math.sqrt(mean_squared_error(y_test, y_pred_lr)),
        "LR_MAE": mean_absolute_error(y_test, y_pred_lr),
        "LR_R2": r2_score(y_test, y_pred_lr),
    }

    metrics_df = pd.DataFrame([results])

    test_df = pd.DataFrame(X_test, columns=features)
    test_df[target_column + "_true"] = y_test
    test_df[target_column + "_pred_rf"] = y_pred_rf
    test_df[target_column + "_pred_lr"] = y_pred_lr

    importances = rf.feature_importances_
    feat_imp_df = pd.DataFrame({"feature": features, "importance": importances}).sort_values(by="importance", ascending=False)
    return rf, lr, metrics_df, test_df, feat_imp_df

def plot_true_vs_pred(test_df, target_column="C_out_mgL", out_dir="output_plots"):
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.scatter(test_df[target_column + "_true"], test_df[target_column + "_pred_rf"], alpha=0.6, s=20)
    mn = min(test_df[target_column + "_true"].min(), test_df[target_column + "_pred_rf"].min())
    mx = max(test_df[target_column + "_true"].max(), test_df[target_column + "_pred_rf"].max())
    plt.plot([mn, mx], [mn, mx], 'k--', linewidth=1)
    plt.xlabel("True C_out (mg/L)")
    plt.ylabel("Predicted C_out (mg/L) - RF")
    plt.tight_layout()
    outpath = os.path.join(out_dir, "true_vs_pred_rf.png")
    plt.savefig(outpath, dpi=200)
    plt.close()
    return outpath

def plot_sensitivity(df, variable="worm_density_no_m2", out_dir="output_plots"):
    os.makedirs(out_dir, exist_ok=True)
    df[variable + "_bin"] = pd.qcut(df[variable], q=12, duplicates='drop')
    agg = df.groupby(variable + "_bin")["removal_pct"].median().reset_index()
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(len(agg)), agg["removal_pct"], marker='o', linewidth=1.5)
    plt.xlabel(variable)
    plt.ylabel("Median Removal (%)")
    plt.tight_layout()
    outpath = os.path.join(out_dir, f"sensitivity_{variable}.png")
    plt.savefig(outpath, dpi=200)
    plt.close()
    return outpath

def plot_feature_importance(feat_imp_df, out_dir="output_plots"):
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.barh(feat_imp_df["feature"], feat_imp_df["importance"])
    plt.tight_layout()
    outpath = os.path.join(out_dir, "feature_importance.png")
    plt.savefig(outpath, dpi=200)
    plt.close()
    return outpath

def save_dataframe(df, filename="vermifilter_dataset.csv"):
    df.to_csv(filename, index=False)
    return os.path.abspath(filename)

def save_metrics(metrics_df, filename="model_metrics.json"):
    metrics = metrics_df.to_dict(orient='records')[0]
    with open(filename, 'w') as f:
        json.dump(metrics, f, indent=2)
    return os.path.abspath(filename)

def save_feature_importance(feat_imp_df, filename="feature_importance.csv"):
    feat_imp_df.to_csv(filename, index=False)
    return os.path.abspath(filename)

def main():
    df = generate_synthetic_dataset(1200, 0.06)
    save_dataframe(df, "vermifilter_dataset.csv")

    rf, lr, metrics_df, test_df, feat_imp_df = train_and_evaluate(df)
    save_metrics(metrics_df, "model_metrics.json")
    save_feature_importance(feat_imp_df, "feature_importance.csv")

    plot_true_vs_pred(test_df)
    plot_sensitivity(df, "worm_density_no_m2")
    plot_sensitivity(df, "Q_m3day")
    plot_feature_importance(feat_imp_df)

    print(metrics_df)
    print(test_df.head())
    print(feat_imp_df)

if __name__ == "__main__":
    main()
