# ============================================================
#  TASK 3: Car Price Prediction with Machine Learning
#  CodeAlpha Data Science Internship
#  Author: [Your Name] | GitHub: CodeAlpha_CarPricePrediction
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

# ── 1. Create Realistic Car Dataset ──────────────────────────
# Swap with: df = pd.read_csv("car data.csv") if you have the file

print("=" * 60)
print("     CAR PRICE PREDICTION — CodeAlpha")
print("=" * 60)

np.random.seed(42)
n = 500

brands = {
    "Maruti":5, "Hyundai":6, "Honda":7, "Toyota":8,
    "Ford":6, "Volkswagen":7, "BMW":9, "Audi":9,
    "Tata":5, "Mahindra":6
}

fuel_types   = ["Petrol", "Diesel", "CNG"]
transmissions = ["Manual", "Automatic"]
seller_types  = ["Dealer", "Individual"]

data = []
for _ in range(n):
    brand = np.random.choice(list(brands.keys()))
    goodwill = brands[brand]
    year = np.random.randint(2005, 2023)
    age = 2024 - year
    km_driven = np.random.randint(5000, 200000)
    fuel = np.random.choice(fuel_types, p=[0.55, 0.35, 0.10])
    transmission = np.random.choice(transmissions, p=[0.65, 0.35])
    seller = np.random.choice(seller_types, p=[0.55, 0.45])
    owner = np.random.choice([1, 2, 3, 4], p=[0.5, 0.3, 0.15, 0.05])
    engine = np.random.choice([800, 1000, 1200, 1400, 1600, 2000, 2500])
    horsepower = engine * np.random.uniform(0.06, 0.09)
    mileage = np.random.uniform(12, 28) if fuel != "CNG" else np.random.uniform(20, 35)
    seats = np.random.choice([4, 5, 6, 7], p=[0.05, 0.70, 0.05, 0.20])

    # Price formula (realistic)
    base_price = (goodwill * 1.2 + horsepower * 0.05 + mileage * 0.3
                  - age * 0.5 - km_driven / 50000
                  + (1.5 if transmission == "Automatic" else 0)
                  + (0.5 if fuel == "Diesel" else 0)
                  - (0.3 * (owner - 1)))
    price = max(0.5, base_price + np.random.normal(0, 1.2))

    data.append([brand, year, km_driven, fuel, transmission,
                 seller, owner, engine, round(horsepower, 1),
                 round(mileage, 1), seats, goodwill, round(price, 2)])

columns = ["Brand","Year","Km_Driven","Fuel_Type","Transmission",
           "Seller_Type","Owner","Engine_CC","Horsepower",
           "Mileage","Seats","Brand_Goodwill","Selling_Price_Lakhs"]

df = pd.DataFrame(data, columns=columns)

print("\n📊 Dataset Shape:", df.shape)
print("\n🔍 First 5 rows:\n", df.head())
print("\n📈 Statistics:\n", df.describe())
print("\n❓ Missing Values:\n", df.isnull().sum())

# ── 2. EDA ────────────────────────────────────────────────────

# Price Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df["Selling_Price_Lakhs"], bins=30, color="#3498db",
             edgecolor="white")
axes[0].set_title("Price Distribution", fontweight="bold")
axes[0].set_xlabel("Price (Lakhs ₹)")
axes[0].set_ylabel("Count")

axes[1].hist(np.log1p(df["Selling_Price_Lakhs"]), bins=30,
             color="#2ecc71", edgecolor="white")
axes[1].set_title("Log-Price Distribution (Normalized)", fontweight="bold")
axes[1].set_xlabel("log(Price)")
plt.tight_layout()
plt.savefig("car_price_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n✅ Price distribution saved.")

# Brand-wise average price
brand_price = df.groupby("Brand")["Selling_Price_Lakhs"].mean().sort_values(ascending=False)
plt.figure(figsize=(10, 5))
bars = plt.bar(brand_price.index, brand_price.values,
               color=plt.cm.viridis(np.linspace(0.2, 0.9, len(brand_price))),
               edgecolor="white")
for bar in bars:
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
             f"₹{bar.get_height():.1f}L", ha="center", fontsize=8, fontweight="bold")
plt.title("Average Car Price by Brand", fontsize=13, fontweight="bold")
plt.ylabel("Average Price (Lakhs ₹)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("car_brand_price.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Brand price chart saved.")

# Scatter — Km_Driven vs Price
plt.figure(figsize=(8, 5))
colors_fuel = {"Petrol": "#e74c3c", "Diesel": "#3498db", "CNG": "#2ecc71"}
for fuel, grp in df.groupby("Fuel_Type"):
    plt.scatter(grp["Km_Driven"], grp["Selling_Price_Lakhs"],
                alpha=0.5, label=fuel, color=colors_fuel[fuel], s=20)
plt.title("Km Driven vs Selling Price", fontsize=12, fontweight="bold")
plt.xlabel("Km Driven")
plt.ylabel("Price (Lakhs ₹)")
plt.legend()
plt.tight_layout()
plt.savefig("car_km_vs_price.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Scatter plot saved.")

# Boxplot — Fuel Type vs Price
plt.figure(figsize=(8, 5))
df.boxplot(column="Selling_Price_Lakhs", by="Fuel_Type",
           patch_artist=True)
plt.suptitle("")
plt.title("Price by Fuel Type", fontsize=12, fontweight="bold")
plt.xlabel("Fuel Type")
plt.ylabel("Price (Lakhs ₹)")
plt.tight_layout()
plt.savefig("car_fuel_vs_price.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Fuel type boxplot saved.")

# ── 3. Feature Engineering & Encoding ────────────────────────
df_ml = df.copy()
df_ml["Car_Age"] = 2024 - df_ml["Year"]
df_ml.drop("Year", axis=1, inplace=True)

le = LabelEncoder()
for col in ["Brand", "Fuel_Type", "Transmission", "Seller_Type"]:
    df_ml[col] = le.fit_transform(df_ml[col])

X = df_ml.drop("Selling_Price_Lakhs", axis=1)
y = df_ml["Selling_Price_Lakhs"]

# ── 4. Correlation Heatmap ────────────────────────────────────
plt.figure(figsize=(10, 7))
corr = df_ml.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, square=True, cbar_kws={"shrink": 0.8})
plt.title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("car_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Correlation heatmap saved.")

# ── 5. Train / Test Split & Scale ────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 6. Model Training & Comparison ───────────────────────────
models = {
    "Linear Regression":    LinearRegression(),
    "Ridge Regression":     Ridge(alpha=1.0),
    "Lasso Regression":     Lasso(alpha=0.1),
    "Decision Tree":        DecisionTreeRegressor(max_depth=8, random_state=42),
    "Random Forest":        RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting":    GradientBoostingRegressor(n_estimators=100, random_state=42),
}

print("\n" + "=" * 60)
print("       MODEL COMPARISON RESULTS")
print("=" * 60)

results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    print(f"\n🤖 {name}")
    print(f"   MAE  : ₹{mae:.4f} Lakhs")
    print(f"   RMSE : ₹{rmse:.4f} Lakhs")
    print(f"   R²   : {r2:.4f}")

# ── 7. Best Model ─────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["R2"])
best_model = models[best_name]
y_pred_best = best_model.predict(X_test_sc)

print("\n" + "=" * 60)
print(f"  🏆 Best Model : {best_name}")
print(f"     MAE  : ₹{results[best_name]['MAE']:.4f} Lakhs")
print(f"     RMSE : ₹{results[best_name]['RMSE']:.4f} Lakhs")
print(f"     R²   : {results[best_name]['R2']:.4f}")
print("=" * 60)

# ── 8. Actual vs Predicted Plot ───────────────────────────────
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred_best, alpha=0.5, color="#3498db", s=25, label="Predictions")
mn, mx = y_test.min(), y_test.max()
plt.plot([mn, mx], [mn, mx], "r--", linewidth=2, label="Perfect Fit")
plt.title(f"Actual vs Predicted — {best_name}", fontsize=12, fontweight="bold")
plt.xlabel("Actual Price (Lakhs ₹)")
plt.ylabel("Predicted Price (Lakhs ₹)")
plt.legend()
plt.tight_layout()
plt.savefig("car_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Actual vs Predicted plot saved.")

# ── 9. Feature Importance (Random Forest) ─────────────────────
rf = models["Random Forest"]
feat_imp = pd.DataFrame({"Feature": X.columns,
                          "Importance": rf.feature_importances_})\
             .sort_values("Importance", ascending=True)

plt.figure(figsize=(8, 6))
plt.barh(feat_imp["Feature"], feat_imp["Importance"],
         color=plt.cm.viridis(np.linspace(0.2, 0.9, len(feat_imp))))
plt.title("Feature Importance — Random Forest", fontsize=12, fontweight="bold")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("car_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Feature importance chart saved.")

# ── 10. R² Score Bar Chart ────────────────────────────────────
names  = list(results.keys())
r2vals = [results[n]["R2"] for n in names]

plt.figure(figsize=(10, 5))
bars = plt.bar(names, r2vals,
               color=["#3498db","#9b59b6","#1abc9c","#e67e22","#2ecc71","#e74c3c"],
               edgecolor="white", width=0.5)
for bar, v in zip(bars, r2vals):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
plt.ylim(0, 1.1)
plt.title("R² Score Comparison — Car Price Prediction",
          fontsize=13, fontweight="bold")
plt.ylabel("R² Score")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("car_model_r2_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ R² comparison chart saved.")

print("\n" + "=" * 60)
print("  ✅ TASK 3 COMPLETE — All outputs saved!")
print("=" * 60)
