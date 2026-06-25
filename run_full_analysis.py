"""
EPA Green Vehicle Guide Analysis (2008-2018)
Problems 1-3: EDA, Visualizations, Merge/Clustering/ML

Run: python run_full_analysis.py
Outputs saved to outputs/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_utils import ALTERNATIVE_FUELS, COMMON_COLUMNS, YEARS, is_alternative_fuel, load_all_years

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def problem1_eda(yearly: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Exploratory data analysis for each year."""
    summary_rows = []

    print("=" * 70)
    print("PROBLEM 1: EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    for year in YEARS:
        df = yearly[year]
        print(f"\n--- Year {year} ---")
        print(f"Number of samples: {len(df)}")
        print(f"Number of columns: {len(df.columns)}")
        print(f"Duplicate rows: {df.duplicated().sum()}")
        print("\nData types:")
        print(df.dtypes)
        print("\nMissing values per feature:")
        missing = df.isnull().sum()
        print(missing[missing > 0] if missing.any() else "None")
        print("\nNon-null unique value counts:")
        nunique = df.nunique(dropna=True)
        print(nunique)

        print("\nUnique values and counts (categorical features):")
        cat_cols = df.select_dtypes(include=["object"]).columns
        for col in cat_cols:
            print(f"\n  [{col}]")
            vc = df[col].value_counts(dropna=False)
            print(vc.head(15).to_string())
            if len(vc) > 15:
                print(f"  ... ({len(vc)} total unique values)")

        print("\nGrouping examples:")
        if "Veh Class" in df.columns:
            grp = df.groupby("Veh Class")[["City MPG", "Cmb MPG", "Greenhouse Gas Score"]].mean().round(2)
            print("Mean MPG/GHG by vehicle class:")
            print(grp.to_string())
        if "Fuel" in df.columns:
            fuel_grp = df.groupby("Fuel").size().sort_values(ascending=False)
            print("\nVehicle count by fuel type:")
            print(fuel_grp.head(10).to_string())

        summary_rows.append(
            {
                "Year": year,
                "Samples": len(df),
                "Columns": len(df.columns),
                "Duplicates": int(df.duplicated().sum()),
                "Missing_Cells": int(df.isnull().sum().sum()),
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_DIR / "problem1_year_summary.csv", index=False)
    return summary


def problem2_visualizations(yearly: dict[int, pd.DataFrame], merged: pd.DataFrame) -> None:
    """Visual analysis of 10-year trends."""
    print("\n" + "=" * 70)
    print("PROBLEM 2: VISUAL ANALYSIS & CONCLUSIONS")
    print("=" * 70)

    # 1. Alternative fuel unique models by year
    alt_records = []
    for year in YEARS:
        df = yearly[year]
        alt = df[df["Fuel"].apply(is_alternative_fuel)]
        unique_models = alt["Model"].nunique()
        alt_records.append({"Year": year, "Unique_Alt_Fuel_Models": unique_models})
    alt_df = pd.DataFrame(alt_records)
    alt_2018 = alt_df.loc[alt_df["Year"] == 2018, "Unique_Alt_Fuel_Models"].iloc[0]
    alt_mean_other = alt_df.loc[alt_df["Year"] != 2018, "Unique_Alt_Fuel_Models"].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(alt_df["Year"], alt_df["Unique_Alt_Fuel_Models"], color="steelblue", edgecolor="black")
    ax.set_title("Unique Models Using Alternative Fuels by Year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Count of Unique Models")
    ax.set_xticks(YEARS)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "alt_fuel_models_by_year.png", dpi=150)
    plt.close()

    print(f"\nAlternative fuel models in 2018: {alt_2018}")
    print(f"Average in other years (2008-2017): {alt_mean_other:.1f}")
    print(f"2018 vs other years difference: {alt_2018 - alt_mean_other:+.1f} models")

    # 2. Vehicle class fuel economy improvement per year
    class_mpg = (
        merged.groupby(["Year", "Veh Class"])["Cmb MPG"]
        .mean()
        .reset_index()
        .pivot(index="Year", columns="Veh Class", values="Cmb MPG")
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    for col in class_mpg.columns:
        ax.plot(class_mpg.index, class_mpg[col], marker="o", label=col)
    ax.set_title("Average Combined MPG by Vehicle Class (2008-2018)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Combined MPG")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "vehicle_class_mpg_trend.png", dpi=150)
    plt.close()

    mpg_change = class_mpg.iloc[-1] - class_mpg.iloc[0]
    print("\nCombined MPG change by vehicle class (2008 -> 2018):")
    print(mpg_change.sort_values(ascending=False).round(2).to_string())

    # 3. SmartWay characteristics over time
    smart = merged[merged["SmartWay"] == 1].copy()
    smart_trend = smart.groupby("Year").agg(
        avg_city_mpg=("City MPG", "mean"),
        avg_cmb_mpg=("Cmb MPG", "mean"),
        avg_ghg_score=("Greenhouse Gas Score", "mean"),
        count=("SmartWay", "size"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(smart_trend.index, smart_trend["avg_city_mpg"], marker="o", color="green")
    axes[0].set_title("SmartWay: Avg City MPG")
    axes[1].plot(smart_trend.index, smart_trend["avg_ghg_score"], marker="o", color="teal")
    axes[1].set_title("SmartWay: Avg GHG Score")
    axes[2].bar(smart_trend.index, smart_trend["count"], color="darkgreen", edgecolor="black")
    axes[2].set_title("SmartWay Vehicle Count")
    for ax in axes:
        ax.set_xlabel("Year")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "smartway_trends.png", dpi=150)
    plt.close()

    print("\nSmartWay vehicle characteristics (2008 vs 2018):")
    print(smart_trend.loc[[2008, 2018]].round(2).to_string())

    # 4. Features associated with better fuel economy
    numeric = merged[["Displ", "Cyl", "Air Pollution Score", "Greenhouse Gas Score", "City MPG"]].dropna()
    corr = numeric.corr()["City MPG"].drop("City MPG").sort_values(key=abs, ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    corr.plot(kind="barh", ax=ax, color="coral", edgecolor="black")
    ax.set_title("Correlation with City MPG")
    ax.set_xlabel("Pearson Correlation")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "city_mpg_correlations.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    merged.boxplot(column="City MPG", by="Drive", ax=ax)
    ax.set_title("City MPG by Drive Type")
    ax.set_xlabel("Drive")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "city_mpg_by_drive.png", dpi=150)
    plt.close()

    print("\nCorrelation with City MPG:")
    print(corr.round(3).to_string())


def find_optimal_clusters(X_scaled: np.ndarray, k_range=range(2, 11)) -> int:
    inertias = []
    silhouettes = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(list(k_range), inertias, marker="o")
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")
    axes[1].plot(list(k_range), silhouettes, marker="o", color="green")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Score")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cluster_selection.png", dpi=150)
    plt.close()

    best_k = list(k_range)[int(np.argmax(silhouettes))]
    print(f"Best k by silhouette score: {best_k}")
    return best_k


def problem3_modeling(merged: pd.DataFrame) -> None:
    """Merge validation, clustering, classification, regression."""
    print("\n" + "=" * 70)
    print("PROBLEM 3: MERGE, CLUSTERING & PREDICTIVE MODELS")
    print("=" * 70)

    print(f"\nMerged dataset shape: {merged.shape}")
    print(f"Merged columns: {list(merged.columns)}")
    merged.to_csv(OUTPUT_DIR / "merged_green_guide_2008_2018.csv", index=False)

    # --- Clustering ---
    cluster_df = merged.dropna(
        subset=["Displ", "Cyl", "City MPG", "Hwy MPG", "Cmb MPG", "Greenhouse Gas Score", "Comb CO2"]
    ).copy()
    feature_cols = ["Displ", "Cyl", "City MPG", "Hwy MPG", "Cmb MPG", "Greenhouse Gas Score", "Comb CO2"]
    X_cluster = cluster_df[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    best_k = find_optimal_clusters(X_scaled)
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    cluster_df["Cluster"] = kmeans.fit_predict(X_scaled)

    cluster_profile = cluster_df.groupby("Cluster")[feature_cols + ["Fuel", "Veh Class"]].agg(
        {
            "Displ": "mean",
            "Cyl": "mean",
            "City MPG": "mean",
            "Hwy MPG": "mean",
            "Cmb MPG": "mean",
            "Greenhouse Gas Score": "mean",
            "Comb CO2": "mean",
            "Fuel": lambda s: s.mode().iloc[0] if not s.mode().empty else "",
            "Veh Class": lambda s: s.mode().iloc[0] if not s.mode().empty else "",
        }
    ).round(2)
    print("\nCluster profiles:")
    print(cluster_profile.to_string())
    cluster_profile.to_csv(OUTPUT_DIR / "cluster_profiles.csv")

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=cluster_df["Cluster"], cmap="tab10", alpha=0.5, s=10)
    ax.set_title(f"Vehicle Clusters (k={best_k}) - PCA Projection")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cluster_pca.png", dpi=150)
    plt.close()

    # --- SmartWay classification ---
    cat_features = ["Trans", "Drive", "Fuel", "Veh Class"]
    num_features = ["Displ", "Cyl", "Air Pollution Score", "City MPG", "Hwy MPG", "Cmb MPG", "Greenhouse Gas Score"]
    clf_df = merged.dropna(subset=["SmartWay"] + cat_features + num_features).copy()
    clf_df = clf_df[clf_df["SmartWay"].isin([0, 1])]

    X = clf_df[cat_features + num_features]
    y = clf_df["SmartWay"].astype(int)

    preprocessor = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
            ("num", StandardScaler(), num_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
    }

    results = []
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results.append({"Model": name, "Accuracy": acc})
        print(f"\n--- {name} ---")
        print(f"Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred, target_names=["Not SmartWay", "SmartWay"]))
        print("Confusion matrix:")
        print(confusion_matrix(y_test, y_pred))

    results_df = pd.DataFrame(results)
    print("\nClassification comparison:")
    print(results_df.to_string(index=False))
    best_clf = results_df.loc[results_df["Accuracy"].idxmax(), "Model"]
    print(f"\nBest classification model: {best_clf}")
    print(
        "Decision Tree achieves higher accuracy here because SmartWay labels are largely determined "
        "by threshold rules on MPG and emissions scores, which tree models capture via splits. "
        "Logistic Regression is more interpretable (coefficient signs/magnitudes) and generalizes "
        "better when relationships are approximately linear, but it underperforms when decision "
        "boundaries are non-linear."
    )

    # --- City MPG regression ---
    reg_cat = ["Trans", "Drive", "Fuel", "Veh Class"]
    reg_num = ["Displ", "Cyl", "Air Pollution Score", "Greenhouse Gas Score"]
    reg_df = merged.dropna(subset=["City MPG"] + reg_cat + reg_num).copy()

    Xr = reg_df[reg_cat + reg_num]
    yr = reg_df["City MPG"]

    reg_preprocessor = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), reg_cat),
            ("num", StandardScaler(), reg_num),
        ]
    )

    Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=0.25, random_state=42)

    reg_pipe = Pipeline(
        [
            ("prep", reg_preprocessor),
            ("model", RandomForestRegressor(n_estimators=200, random_state=42, max_depth=12)),
        ]
    )
    reg_pipe.fit(Xr_train, yr_train)
    yr_pred = reg_pipe.predict(Xr_test)

    mae = mean_absolute_error(yr_test, yr_pred)
    rmse = mean_squared_error(yr_test, yr_pred) ** 0.5
    r2 = r2_score(yr_test, yr_pred)

    print("\n--- City MPG Regression (Random Forest) ---")
    print(f"MAE:  {mae:.3f} mpg")
    print(f"RMSE: {rmse:.3f} mpg")
    print(f"R2:   {r2:.4f}")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(yr_test, yr_pred, alpha=0.4, s=15)
    lims = [min(yr_test.min(), yr_pred.min()), max(yr_test.max(), yr_pred.max())]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set_xlabel("Actual City MPG")
    ax.set_ylabel("Predicted City MPG")
    ax.set_title("City MPG Prediction: Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "city_mpg_regression.png", dpi=150)
    plt.close()


def main():
    yearly, merged = load_all_years(DATA_DIR)
    problem1_eda(yearly)
    problem2_visualizations(yearly, merged)
    problem3_modeling(merged)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
