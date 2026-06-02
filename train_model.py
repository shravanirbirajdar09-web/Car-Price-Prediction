# -*- coding: utf-8 -*-
# =============================================================================
# Car Price Prediction - Machine Learning Training Script
# Author: CodeAlpha Internship Project
# Description: End-to-end ML pipeline for predicting used car prices
# =============================================================================

import sys
import io

# Force UTF-8 output on all platforms (fixes Windows cp1252 encoding issues)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import os
import warnings
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 0. Setup Directories
# ─────────────────────────────────────────────
for folder in ['dataset', 'images', 'models', 'outputs']:
    os.makedirs(folder, exist_ok=True)

# ─────────────────────────────────────────────
# 1. Data Collection
# ─────────────────────────────────────────────
print("=" * 65)
print("   CAR PRICE PREDICTION - MACHINE LEARNING PROJECT")
print("=" * 65)
print("\n[1/6] Loading Dataset ...")


def load_dataset():
    """Load dataset via kagglehub or fallback to synthetic data."""
    csv_path = os.path.join('dataset', 'car_price_dataset.csv')

    # ── Try kagglehub first ──
    try:
        import kagglehub
        path = kagglehub.dataset_download(
            "vijayaadithyanvg/car-price-predictionused-cars"
        )
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith('.csv'):
                    src = os.path.join(root, f)
                    df = pd.read_csv(src)
                    df.to_csv(csv_path, index=False)
                    print(f"   [OK] Dataset downloaded via kagglehub: {src}")
                    return df
    except Exception as e:
        print(f"   [WARN] kagglehub failed: {type(e).__name__}. Generating synthetic dataset ...")

    # ── Fallback: generate realistic synthetic data ──
    np.random.seed(42)
    n = 1500

    brands      = ['Maruti', 'Hyundai', 'Honda', 'Toyota', 'Ford',
                   'Tata', 'Mahindra', 'Kia', 'Volkswagen', 'Renault']
    fuels       = ['Petrol', 'Diesel', 'CNG', 'Electric']
    sellers     = ['Individual', 'Dealer', 'Trustmark Dealer']
    trans       = ['Manual', 'Automatic']
    owners_list = ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner']

    brand_arr  = np.random.choice(brands, n)
    year_arr   = np.random.randint(2005, 2024, n)
    fuel_arr   = np.random.choice(fuels, n, p=[0.55, 0.30, 0.10, 0.05])
    seller_arr = np.random.choice(sellers, n, p=[0.45, 0.40, 0.15])
    trans_arr  = np.random.choice(trans, n, p=[0.60, 0.40])
    owner_arr  = np.random.choice(owners_list, n, p=[0.50, 0.30, 0.15, 0.05])
    km_arr     = np.random.randint(5000, 200001, n)
    mileage    = np.round(np.random.uniform(10, 30, n), 1)
    engine_arr = np.random.choice([796, 998, 1197, 1248, 1398, 1498, 1582,
                                   1968, 2179, 2494], n)
    max_power  = np.round(engine_arr * np.random.uniform(0.05, 0.08, n), 1)

    # Realistic price logic
    base  = 300000
    age   = 2024 - year_arr
    price = (base
             + (brand_arr == 'Toyota')    * 200000
             + (brand_arr == 'Honda')     * 150000
             + (brand_arr == 'Hyundai')   * 100000
             + (brand_arr == 'Kia')       * 120000
             + (fuel_arr  == 'Diesel')    * 80000
             + (fuel_arr  == 'Electric')  * 400000
             + (trans_arr == 'Automatic') * 120000
             + engine_arr * 150
             - age * 30000
             - km_arr * 0.5
             + np.random.normal(0, 50000, n))
    price = np.clip(price, 50000, 3000000).astype(int)

    df = pd.DataFrame({
        'Car_Name':      [f"{b} Model-{np.random.randint(1,10)}" for b in brand_arr],
        'Brand':         brand_arr,
        'Year':          year_arr,
        'Selling_Price': price,
        'Km_Driven':     km_arr,
        'Fuel_Type':     fuel_arr,
        'Seller_Type':   seller_arr,
        'Transmission':  trans_arr,
        'Owner':         owner_arr,
        'Mileage':       mileage,
        'Engine':        engine_arr,
        'Max_Power':     max_power,
    })

    # Inject realistic missing values
    for col in ['Mileage', 'Engine', 'Max_Power']:
        idx = np.random.choice(df.index, size=30, replace=False)
        df.loc[idx, col] = np.nan

    df.to_csv(csv_path, index=False)
    print(f"   [OK] Synthetic dataset saved: {csv_path}  (rows={n})")
    return df


df = load_dataset()

# ── Basic Info ──
SEP = "-" * 55
print(f"\n{SEP}")
print("   DATASET OVERVIEW")
print(SEP)
print(f"\n   First 5 Rows:\n{df.head().to_string()}")
print(f"\n   Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\n   Columns: {list(df.columns)}")
print(f"\n   Data Types:\n{df.dtypes.to_string()}")
print(f"\n   Missing Values:\n{df.isnull().sum().to_string()}")
print(f"\n   Statistical Summary:\n{df.describe().round(2).to_string()}")


# ─────────────────────────────────────────────
# 2. Data Preprocessing
# ─────────────────────────────────────────────
print(f"\n{SEP}")
print("[2/6] Data Preprocessing ...")
print(SEP)

df_clean = df.copy()

# Remove duplicates
before = len(df_clean)
df_clean.drop_duplicates(inplace=True)
print(f"   Duplicates removed: {before - len(df_clean)}")

# Handle missing values
num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df_clean.select_dtypes(include=['object']).columns.tolist()

for col in num_cols:
    if df_clean[col].isnull().sum() > 0:
        median_val = df_clean[col].median()
        df_clean[col].fillna(median_val, inplace=True)
        print(f"   Filled '{col}' NaN with median = {median_val:.2f}")

for col in cat_cols:
    if df_clean[col].isnull().sum() > 0:
        mode_val = df_clean[col].mode()[0]
        df_clean[col].fillna(mode_val, inplace=True)
        print(f"   Filled '{col}' NaN with mode = {mode_val}")

# Feature Engineering
df_clean['Car_Age'] = 2024 - df_clean['Year']
df_clean['KM_per_Year'] = (
    df_clean['Km_Driven'] / df_clean['Car_Age'].replace(0, 1)
).round(1)
print("   [OK] Feature engineering: Car_Age, KM_per_Year")

# Encode categorical columns
le = LabelEncoder()
encode_cols = ['Brand', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner']
encode_cols_all = (['Car_Name'] + encode_cols
                   if 'Car_Name' in df_clean.columns else encode_cols)

label_encoders = {}
for col in encode_cols_all:
    if col in df_clean.columns:
        le_copy = LabelEncoder()
        le_copy.fit(df_clean[col].astype(str))
        df_clean[col + '_enc'] = le_copy.transform(df_clean[col].astype(str))
        label_encoders[col] = le_copy

print(f"   [OK] Encoded columns: {encode_cols_all}")

# Feature Selection
feature_cols = [
    'Brand_enc', 'Year', 'Car_Age', 'Km_Driven', 'KM_per_Year',
    'Fuel_Type_enc', 'Seller_Type_enc', 'Transmission_enc', 'Owner_enc',
    'Mileage', 'Engine', 'Max_Power'
]
target_col = 'Selling_Price'

feature_cols = [c for c in feature_cols if c in df_clean.columns]
X = df_clean[feature_cols]
y = df_clean[target_col]

print(f"   [OK] Features selected: {feature_cols}")
print(f"   [OK] Target: {target_col}")
print(f"   [OK] X shape: {X.shape}, y shape: {y.shape}")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("   [OK] Features scaled with StandardScaler")

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"   [OK] Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")


# ─────────────────────────────────────────────
# 3. EDA Visualizations
# ─────────────────────────────────────────────
print(f"\n{SEP}")
print("[3/6] Exploratory Data Analysis ...")
print(SEP)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
    'figure.dpi': 120
})
BG = "#f8f9fa"


def save_fig(name):
    path = os.path.join('images', name)
    plt.savefig(path, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"   [OK] Saved: {path}")


# ── 3.1 Price Distribution ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
fig.suptitle("Selling Price Distribution", fontsize=16, fontweight='bold')
axes[0].set_facecolor(BG)
axes[1].set_facecolor(BG)
sns.histplot(df_clean['Selling_Price'], bins=50, kde=True, color='#6C63FF', ax=axes[0])
axes[0].set_title("Price Histogram")
axes[0].set_xlabel("Selling Price (INR)")
sns.histplot(np.log1p(df_clean['Selling_Price']), bins=50, kde=True, color='#FF6584', ax=axes[1])
axes[1].set_title("Log-Transformed Price")
axes[1].set_xlabel("log(Selling Price)")
plt.tight_layout()
save_fig("01_price_distribution.png")

# ── 3.2 Brand-wise Price ──
if 'Brand' in df_clean.columns:
    brand_price = (df_clean.groupby('Brand')['Selling_Price']
                   .median()
                   .sort_values(ascending=False)
                   .head(10))
    fig, ax = plt.subplots(figsize=(14, 6), facecolor=BG)
    ax.set_facecolor(BG)
    colors = sns.color_palette("viridis", len(brand_price))
    bars = ax.bar(brand_price.index, brand_price.values / 1e5,
                  color=colors, edgecolor='white', linewidth=0.8)
    ax.set_title("Median Selling Price by Brand (Top 10)", fontsize=15, fontweight='bold')
    ax.set_xlabel("Brand")
    ax.set_ylabel("Median Price (Lakhs INR)")
    for bar, val in zip(bars, brand_price.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f'{val/1e5:.1f}L', ha='center', fontsize=9, fontweight='bold')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    save_fig("02_brand_price.png")

# ── 3.3 Correlation Heatmap ──
fig, ax = plt.subplots(figsize=(12, 9), facecolor=BG)
ax.set_facecolor(BG)
corr_df = df_clean[feature_cols + [target_col]].corr()
mask = np.triu(np.ones_like(corr_df, dtype=bool))
sns.heatmap(corr_df, mask=mask, annot=True, fmt=".2f",
            cmap='coolwarm', center=0, linewidths=0.5,
            ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight='bold')
plt.tight_layout()
save_fig("03_correlation_heatmap.png")

# ── 3.4 Fuel Type Analysis ──
if 'Fuel_Type' in df_clean.columns:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fuel_counts = df_clean['Fuel_Type'].value_counts()
    colors_p = sns.color_palette("Set2", len(fuel_counts))
    axes[0].pie(fuel_counts.values, labels=fuel_counts.index,
                autopct='%1.1f%%', colors=colors_p,
                startangle=90, wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    axes[0].set_title("Fuel Type Distribution")
    fuel_price = df_clean.groupby('Fuel_Type')['Selling_Price'].median() / 1e5
    axes[1].bar(fuel_price.index, fuel_price.values,
                color=colors_p[:len(fuel_price)], edgecolor='white')
    axes[1].set_title("Median Price by Fuel Type")
    axes[1].set_ylabel("Median Price (Lakhs INR)")
    axes[0].set_facecolor(BG)
    axes[1].set_facecolor(BG)
    fig.patch.set_facecolor(BG)
    plt.tight_layout()
    save_fig("04_fuel_type_analysis.png")

# ── 3.5 Transmission Analysis ──
if 'Transmission' in df_clean.columns:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    t_counts = df_clean['Transmission'].value_counts()
    axes[0].pie(t_counts.values, labels=t_counts.index,
                autopct='%1.1f%%',
                colors=['#6C63FF', '#FF6584'],
                startangle=90,
                wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    axes[0].set_title("Transmission Distribution")
    sns.boxplot(data=df_clean, x='Transmission', y='Selling_Price',
                palette=['#6C63FF', '#FF6584'], ax=axes[1])
    axes[1].set_title("Price by Transmission Type")
    axes[1].set_ylabel("Selling Price (INR)")
    axes[1].yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f'{x/1e5:.0f}L'))
    fig.patch.set_facecolor(BG)
    axes[0].set_facecolor(BG)
    axes[1].set_facecolor(BG)
    plt.tight_layout()
    save_fig("05_transmission_analysis.png")

# ── 3.6 Year vs Price ──
fig, ax = plt.subplots(figsize=(14, 6), facecolor=BG)
ax.set_facecolor(BG)
year_price = df_clean.groupby('Year')['Selling_Price'].median() / 1e5
ax.plot(year_price.index, year_price.values, 'o-',
        color='#6C63FF', linewidth=2.5, markersize=8,
        markerfacecolor='white', markeredgewidth=2)
ax.fill_between(year_price.index, year_price.values, alpha=0.15, color='#6C63FF')
ax.set_title("Year vs Median Selling Price", fontsize=15, fontweight='bold')
ax.set_xlabel("Manufacturing Year")
ax.set_ylabel("Median Price (Lakhs INR)")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.1f}L'))
plt.tight_layout()
save_fig("06_year_vs_price.png")

# ── 3.7 Mileage vs Price ──
fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
ax.set_facecolor(BG)
sc = ax.scatter(df_clean['Mileage'], df_clean['Selling_Price'] / 1e5,
                c=df_clean['Car_Age'], cmap='viridis',
                alpha=0.6, edgecolors='none', s=40)
plt.colorbar(sc, ax=ax, label='Car Age (years)')
ax.set_title("Mileage vs Selling Price", fontsize=15, fontweight='bold')
ax.set_xlabel("Mileage (km/l)")
ax.set_ylabel("Selling Price (Lakhs INR)")
plt.tight_layout()
save_fig("07_mileage_vs_price.png")

# ── 3.8 Engine vs Price ──
fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
ax.set_facecolor(BG)
sc = ax.scatter(df_clean['Engine'], df_clean['Selling_Price'] / 1e5,
                c=df_clean['Km_Driven'], cmap='plasma',
                alpha=0.6, edgecolors='none', s=40)
plt.colorbar(sc, ax=ax, label='KM Driven')
ax.set_title("Engine Size vs Selling Price", fontsize=15, fontweight='bold')
ax.set_xlabel("Engine (cc)")
ax.set_ylabel("Selling Price (Lakhs INR)")
plt.tight_layout()
save_fig("08_engine_vs_price.png")

print("   [OK] All EDA charts saved to images/")


# ─────────────────────────────────────────────
# 4. Model Training
# ─────────────────────────────────────────────
print(f"\n{SEP}")
print("[4/6] Training Machine Learning Models ...")
print(SEP)

models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree':     DecisionTreeRegressor(max_depth=10, random_state=42),
    'Random Forest':     RandomForestRegressor(n_estimators=150, max_depth=12,
                                               random_state=42, n_jobs=-1),
}

results = {}

for name, model in models.items():
    print(f"\n   Training: {name} ...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2   = r2_score(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    results[name] = {
        'model':  model,
        'y_pred': y_pred,
        'R2':     r2,
        'MAE':    mae,
        'MSE':    mse,
        'RMSE':   rmse,
    }

    print(f"      R2   = {r2:.4f}")
    print(f"      MAE  = INR {mae:,.0f}")
    print(f"      MSE  = INR {mse:,.0f}")
    print(f"      RMSE = INR {rmse:,.0f}")


# ─────────────────────────────────────────────
# 5. Model Evaluation
# ─────────────────────────────────────────────
print(f"\n{SEP}")
print("[5/6] Model Evaluation & Visualization ...")
print(SEP)

# Performance Comparison Table
perf_df = pd.DataFrame({
    'Model':    list(results.keys()),
    'R2 Score': [results[m]['R2']   for m in results],
    'MAE':      [results[m]['MAE']  for m in results],
    'MSE':      [results[m]['MSE']  for m in results],
    'RMSE':     [results[m]['RMSE'] for m in results],
})
perf_df = perf_df.sort_values('R2 Score', ascending=False).reset_index(drop=True)
perf_df.to_csv('outputs/model_performance.csv', index=False)
print(f"\n   Performance Comparison:")
print(perf_df.to_string(index=False))

# Best Model
best_model_name = perf_df.iloc[0]['Model']
best_model      = results[best_model_name]['model']
best_y_pred     = results[best_model_name]['y_pred']
print(f"\n   [BEST] Best Model: {best_model_name}")
print(f"      R2 = {results[best_model_name]['R2']:.4f}")

# ── 5.1 Actual vs Predicted ──
fig, ax = plt.subplots(figsize=(10, 8), facecolor=BG)
ax.set_facecolor(BG)
sc = ax.scatter(y_test / 1e5, best_y_pred / 1e5,
                alpha=0.5, edgecolors='none',
                c=abs(y_test.values - best_y_pred) / 1e5,
                cmap='plasma', s=40)
plt.colorbar(sc, ax=ax, label='Absolute Error (Lakhs INR)')
lim = max(y_test.max(), best_y_pred.max()) / 1e5
ax.plot([0, lim], [0, lim], 'r--', linewidth=2, label='Perfect Prediction')
ax.set_xlabel("Actual Price (Lakhs INR)")
ax.set_ylabel("Predicted Price (Lakhs INR)")
ax.set_title(f"Actual vs Predicted Price\n({best_model_name})",
             fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
save_fig("09_actual_vs_predicted.png")

# ── 5.2 Error Analysis ──
errors = y_test.values - best_y_pred
fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
for ax in axes:
    ax.set_facecolor(BG)
sns.histplot(errors / 1e5, bins=50, kde=True, color='#6C63FF', ax=axes[0])
axes[0].axvline(0, color='red', linestyle='--', linewidth=1.5)
axes[0].set_title("Residuals Distribution")
axes[0].set_xlabel("Residual (Lakhs INR)")
axes[1].scatter(best_y_pred / 1e5, errors / 1e5,
                alpha=0.5, color='#FF6584', edgecolors='none', s=30)
axes[1].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[1].set_title("Residuals vs Predicted")
axes[1].set_xlabel("Predicted Price (Lakhs INR)")
axes[1].set_ylabel("Residual (Lakhs INR)")
fig.suptitle("Error Analysis", fontsize=15, fontweight='bold')
plt.tight_layout()
save_fig("10_error_analysis.png")

# ── 5.3 Feature Importance ──
if hasattr(best_model, 'feature_importances_'):
    fi = pd.Series(best_model.feature_importances_, index=feature_cols)
    fi = fi.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7), facecolor=BG)
    ax.set_facecolor(BG)
    colors_fi = sns.color_palette("viridis", len(fi))
    bars = ax.barh(fi.index, fi.values * 100, color=colors_fi, edgecolor='white')
    ax.set_title("Feature Importance", fontsize=15, fontweight='bold')
    ax.set_xlabel("Importance (%)")
    for bar, val in zip(bars, fi.values * 100):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                f'{val:.1f}%', va='center', fontsize=9)
    plt.tight_layout()
    save_fig("11_feature_importance.png")

# ── 5.4 Model Comparison Chart ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
model_names = list(results.keys())
r2_vals  = [results[m]['R2']      for m in model_names]
mae_vals = [results[m]['MAE']/1e5 for m in model_names]
colors_m = ['#6C63FF', '#FF6584', '#43B89C']

axes[0].bar(model_names, r2_vals, color=colors_m, edgecolor='white')
axes[0].set_ylim(0, 1.1)
axes[0].set_title("R2 Score Comparison")
axes[0].set_ylabel("R2 Score")
for i, v in enumerate(r2_vals):
    axes[0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')

axes[1].bar(model_names, mae_vals, color=colors_m, edgecolor='white')
axes[1].set_title("MAE Comparison (Lakhs INR)")
axes[1].set_ylabel("MAE (Lakhs INR)")
for i, v in enumerate(mae_vals):
    axes[1].text(i, v + 0.1, f'{v:.2f}L', ha='center', fontweight='bold')

for ax in axes:
    ax.set_facecolor(BG)
    ax.tick_params(axis='x', rotation=15)
fig.patch.set_facecolor(BG)
fig.suptitle("Model Performance Comparison", fontsize=15, fontweight='bold')
plt.tight_layout()
save_fig("12_model_comparison.png")


# ─────────────────────────────────────────────
# 6. Save Model & Artifacts
# ─────────────────────────────────────────────
print(f"\n{SEP}")
print("[6/6] Saving Models & Artifacts ...")
print(SEP)

joblib.dump(best_model,      'models/best_model.pkl')
joblib.dump(scaler,          'models/scaler.pkl')
joblib.dump(label_encoders,  'models/label_encoders.pkl')
joblib.dump(feature_cols,    'models/feature_cols.pkl')

meta = {
    'best_model_name': best_model_name,
    'r2_score':        results[best_model_name]['R2'],
    'mae':             results[best_model_name]['MAE'],
    'rmse':            results[best_model_name]['RMSE'],
    'feature_cols':    feature_cols,
    'all_results': {
        m: {k: v for k, v in results[m].items()
            if k not in ('model', 'y_pred')}
        for m in results
    }
}
with open('models/model_metadata.json', 'w') as f:
    json.dump(meta, f, indent=4, default=str)

df_clean.to_csv('outputs/cleaned_dataset.csv', index=False)

print("   [OK] models/best_model.pkl")
print("   [OK] models/scaler.pkl")
print("   [OK] models/label_encoders.pkl")
print("   [OK] models/feature_cols.pkl")
print("   [OK] models/model_metadata.json")
print("   [OK] outputs/cleaned_dataset.csv")
print("   [OK] outputs/model_performance.csv")

print(f"\n{'='*65}")
print(f"   TRAINING COMPLETE!")
print(f"   Best Model : {best_model_name}")
print(f"   R2 Score   : {results[best_model_name]['R2']:.4f}")
print(f"   MAE        : INR {results[best_model_name]['MAE']:,.0f}")
print(f"   RMSE       : INR {results[best_model_name]['RMSE']:,.0f}")
print(f"{'='*65}")
print("   Run --> streamlit run app.py")
print(f"{'='*65}\n")
