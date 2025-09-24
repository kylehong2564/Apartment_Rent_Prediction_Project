import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# =========================
# ⚙️ Config
# =========================
SAMPLE_N   = 10000        # Number of rows to sample (None = use all)
STATE_FILTER = ["DC","MD","VA"]  # Example: ["DC","MD","VA"] or None
CITY_FILTER  = None       # Example: ["Washington","Arlington"] or None
N_TREES    = 100          # RF trees (speed vs. accuracy)
SHAP_N     = 500          # SHAP sample size
SAVE_FOLIUM = True        # Save interactive city bias map (HTML)
TOP_K_WATERFALL = 3       # How many top overestimated samples to explain

# =========================
# Step 1: Load dataset
# =========================
t0 = time.time()
df = pd.read_csv(
    "apartments_for_rent_classified_100K.csv",
    sep=";", encoding="latin1", engine="python", on_bad_lines="skip"
)
print(f"Step 1 done (Load dataset) in {time.time()-t0:.2f}s")

# =========================
# Step 2: Select features/target
# =========================
features = ["bedrooms", "bathrooms", "square_feet", "state", "cityname", "pets_allowed"]
target   = "price"

df_model = df[features + [target]].dropna()
df_model["pets_allowed"] = df_model["pets_allowed"].astype(str)

# Optional region filtering
if STATE_FILTER is not None:
    df_model = df_model[df_model["state"].isin(STATE_FILTER)]
if CITY_FILTER is not None:
    df_model = df_model[df_model["cityname"].isin(CITY_FILTER)]

# =========================
# Step 3: Outlier removal
# =========================
df_model = df_model[
    (df_model["price"] > 200) & (df_model["price"] < 10000) &
    (df_model["square_feet"] > 100) & (df_model["square_feet"] < 5000)
]

# =========================
# Step 4: Sampling for speed
# =========================
if SAMPLE_N is not None and len(df_model) > SAMPLE_N:
    df_model = df_model.sample(n=SAMPLE_N, random_state=42)
print("Dataset size after filtering/sampling:", len(df_model))

# =========================
# Step 5: Train/test split
# =========================
X = df_model[features]
y = df_model[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# Step 6: Preprocessing (OneHotEncoder → dense)
# =========================
try:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)  # sklearn >= 1.2
except TypeError:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)         # older sklearn

categorical = ["state", "cityname", "pets_allowed"]
numeric     = ["bedrooms", "bathrooms", "square_feet"]

preprocessor = ColumnTransformer([
    ("cat", ohe, categorical),
    ("num", "passthrough", numeric)
])

# =========================
# Step 7: Model training (RandomForest)
# =========================
t0 = time.time()
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=N_TREES, random_state=42, n_jobs=-1
    ))
])
model.fit(X_train, y_train)
print(f"Step 7 done (Model training) in {time.time()-t0:.2f}s")

# =========================
# Step 8: Evaluate
# =========================
t0 = time.time()
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Step 8 done (Evaluation) in {time.time()-t0:.2f}s")
print("Model RMSE:", round(rmse, 2))

# =========================
# Step 9: Feature Importance (top 15)
# =========================
importances   = model.named_steps["regressor"].feature_importances_
feature_names = model.named_steps["preprocessor"].get_feature_names_out()

idx = np.argsort(importances)[-15:]
plt.figure(figsize=(7,6))
plt.barh(range(len(idx)), importances[idx], align="center")
plt.yticks(range(len(idx)), [feature_names[i] for i in idx])
plt.xlabel("Feature Importance")
plt.title("Top Features Influencing Rent Price")
plt.tight_layout()
plt.show()

# =========================
# Step 10: SHAP (robust settings, sampled)
# =========================
t0 = time.time()
X_test_trans = model.named_steps["preprocessor"].transform(X_test)
if not isinstance(X_test_trans, np.ndarray):
    X_test_trans = X_test_trans.toarray()
X_test_trans = np.asarray(X_test_trans, dtype=np.float64)

X_shap = X_test_trans[:SHAP_N] if X_test_trans.shape[0] > SHAP_N else X_test_trans

explainer = shap.TreeExplainer(
    model.named_steps["regressor"],
    feature_perturbation="tree_path_dependent",
    model_output="raw"
)
shap_values = explainer.shap_values(X_shap, check_additivity=False)
shap.summary_plot(shap_values, features=X_shap, feature_names=feature_names)
print(f"Step 10 done (SHAP) in {time.time()-t0:.2f}s")

# =========================
# Step 11: Actual vs Predicted scatter
# =========================
plt.figure(figsize=(7,7))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([0, 5000], [0, 5000], linestyle="--")  # y = x
plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.title(f"Actual vs Predicted Apartment Prices (Sampled)\nRMSE = {rmse:.2f}")
plt.xlim(0, 5000); plt.ylim(0, 5000)
plt.tight_layout()
plt.show()

# =========================
# Step 12: Over/Under analysis + Top-10 table + Waterfalls
# =========================
# 12.1 Residuals
residuals = y_pred - y_test.values  # Pred - Actual
over_mask = residuals > 0
under_mask = ~over_mask

# 12.2 Over/Under-highlighted scatter
plt.figure(figsize=(7,7))
plt.scatter(y_test.values[under_mask], y_pred[under_mask], alpha=0.6, label="Underestimation")
plt.scatter(y_test.values[over_mask],  y_pred[over_mask],  alpha=0.6, label="Overestimation")
plt.plot([0, 5000], [0, 5000], linestyle="--")
plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.title("Actual vs Predicted with Over/Under Highlight")
plt.xlim(0, 5000); plt.ylim(0, 5000)
plt.legend()
plt.tight_layout()
plt.show()

# 12.3 Residuals vs Actual
plt.figure(figsize=(7,5))
plt.scatter(y_test.values, residuals, alpha=0.6)
plt.axhline(0, linestyle="--")
plt.xlabel("Actual Price ($)")
plt.ylabel("Residual (Pred - Actual)")
plt.title("Residuals vs Actual Price")
plt.tight_layout()
plt.show()

# 12.4 Top-10 most overestimated
top_over_idx = np.argsort(residuals)[-10:][::-1]
top_over = X_test.iloc[top_over_idx].copy()
top_over["Actual"] = y_test.iloc[top_over_idx].values
top_over["Predicted"] = y_pred[top_over_idx]
top_over["Residual(P-A)"] = residuals[top_over_idx]
print("\n=== Top 10 Overestimated Listings ===")
print(top_over.head(10))

# 12.5 SHAP waterfalls for TOP_K_WATERFALL most overestimated samples
top_k_indices = top_over_idx[:TOP_K_WATERFALL]
X_water = X_test_trans[top_k_indices]
shap_vals_water = explainer.shap_values(X_water, check_additivity=False)

for i in range(X_water.shape[0]):
    base = explainer.expected_value
    base_scalar = float(np.ravel(base)[0]) if isinstance(base, (list, np.ndarray)) else float(base)
    exp = shap.Explanation(
        values=shap_vals_water[i],
        base_values=base_scalar,
        data=X_water[i],
        feature_names=feature_names
    )
    shap.plots.waterfall(exp)

# =========================
# Step 13: City-level bias map (Folium, optional)
# =========================
if SAVE_FOLIUM:
    # Average residual per (state, city)
    city_residuals = X_test[["state", "cityname"]].copy()
    city_residuals["Residual"] = residuals
    avg_resid = (city_residuals
                 .groupby(["state", "cityname"], as_index=False)["Residual"]
                 .mean()
                 .rename(columns={"Residual": "avg_residual"}))

    # Pull coordinates from original df
    geo_cols = ["state", "cityname", "latitude", "longitude"]
    if all(c in df.columns for c in geo_cols):
        geo = df[geo_cols].dropna()
        states_seen = set(X_test["state"].unique())
        geo = geo[geo["state"].isin(states_seen)]
        city_coords = (geo.groupby(["state","cityname"], as_index=False)[["latitude","longitude"]]
                       .mean())

        city_map = avg_resid.merge(city_coords, on=["state","cityname"], how="inner")

        if not city_map.empty:
            import folium
            center_lat = city_map["latitude"].mean()
            center_lon = city_map["longitude"].mean()
            fmap = folium.Map(location=[center_lat, center_lon], zoom_start=7, tiles="cartodbpositron")

            for _, row in city_map.iterrows():
                color = "red" if row["avg_residual"] > 0 else "blue"
                radius = min(20, max(3, abs(row["avg_residual"]) / 50))
                popup = f"{row['cityname']}, {row['state']}<br>Avg Residual: {row['avg_residual']:.2f}"
                folium.CircleMarker(
                    location=[row["latitude"], row["longitude"]],
                    radius=radius,
                    color=color,
                    fill=True,
                    fill_opacity=0.6,
                    popup=popup
                ).add_to(fmap)

            fmap.save("city_bias_map.html")
            print("Saved interactive city map to: city_bias_map.html")
        else:
            print("No city coordinates matched the test set; Folium map not created.")
    else:
        print("Original dataframe `df` must contain latitude/longitude to build Folium map.")

# =========================
# Step 14: Prediction example
# =========================
new_apartment = pd.DataFrame([{
    "bedrooms": 2,
    "bathrooms": 1.5,
    "square_feet": 1500,
    "state": "VA",
    "cityname": "Arlington",
    "pets_allowed": "Cats,Dogs"
}])
pred_price = model.predict(new_apartment)[0]
print("Predicted Monthly Rent Price: $", round(pred_price, 2))
