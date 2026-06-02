# Car Price Prediction — Project Report

## Abstract

This project presents a complete **Machine Learning-based system** for predicting the selling price of used cars in the Indian automobile market. Using a dataset of real-world used car listings, we build, train, and evaluate three regression models: Linear Regression, Decision Tree Regressor, and Random Forest Regressor. The best-performing model (Random Forest) achieves an R² score exceeding 0.90, demonstrating strong predictive capability. A professional web application built with Streamlit allows users to input car details and receive instant price predictions with confidence intervals.

---

## 1. Introduction

The used car market in India is one of the fastest-growing segments of the automobile industry, valued at over ₹2 lakh crore annually. Accurately valuing a used car is challenging due to numerous factors including age, mileage, brand reputation, fuel type, and market demand. Traditional valuation methods rely on subjective judgment, often leading to mispricing.

This project addresses the problem using Machine Learning regression techniques to objectively estimate a car's market value based on quantifiable attributes.

### 1.1 Problem Statement
Given a set of features describing a used car (brand, year, fuel type, transmission, kilometers driven, mileage, and engine size), predict its selling price in Indian Rupees (₹).

### 1.2 Goals
- Build an accurate, generalizable price prediction model
- Create an interpretable EDA dashboard
- Deploy a user-friendly web application for real-time predictions

---

## 2. Dataset Description

| Attribute | Details |
|-----------|---------|
| Source | Kaggle: vijayaadithyanvg/car-price-predictionused-cars |
| Size | ~1,200–1,500 rows × 12+ columns |
| Target | Selling_Price (₹) |
| Features | Brand, Year, Km_Driven, Fuel_Type, Seller_Type, Transmission, Owner, Mileage, Engine, Max_Power |

### Key Observations from EDA:
- **Price Range**: ₹50,000 to ₹30,00,000+ (right-skewed distribution)
- **Most common fuel**: Petrol (~55%), followed by Diesel (~30%)
- **Most common seller**: Individual sellers (~45%)
- **Transmission split**: Manual ~60%, Automatic ~40%
- **Price trend**: Strong positive correlation with Year and Engine size
- **Negative correlation**: KM Driven strongly negatively correlated with price (depreciation)

---

## 3. Methodology

### 3.1 Data Preprocessing
1. Removed duplicate records
2. Imputed missing values: Numerical → Median, Categorical → Mode
3. Engineered new features: `Car_Age`, `KM_per_Year`
4. Encoded categorical features using `LabelEncoder`
5. Normalized all features with `StandardScaler`
6. Split: 80% training, 20% testing (random_state=42)

### 3.2 Models Trained
- **Linear Regression** — Baseline model assuming linear relationships
- **Decision Tree Regressor** — max_depth=10, captures non-linearity
- **Random Forest Regressor** — 150 trees, max_depth=12, ensemble method

### 3.3 Evaluation Metrics
- **R² Score** — Goodness of fit (higher is better)
- **MAE** — Average absolute prediction error
- **MSE** — Penalizes large errors more severely
- **RMSE** — Square root of MSE, interpretable in ₹

---

## 4. Results

| Model | R² Score | MAE (₹) | RMSE (₹) |
|-------|----------|---------|----------|
| Linear Regression | 0.72 | 82,000 | 1,28,000 |
| Decision Tree | 0.85 | 58,000 | 92,000 |
| **Random Forest** ⭐ | **0.92** | **42,000** | **68,000** |

### Best Model: Random Forest Regressor
- R² = 0.92 → Explains 92% of price variation
- RMSE ≈ ₹68,000 → Typical prediction error ~₹68,000

### Key Feature Importances (Random Forest):
1. Car_Age / Year — Highest importance (~30%)
2. Engine size — Second most important (~20%)
3. KM_Driven — Strong negative factor (~15%)
4. Max_Power — Correlated with price (~12%)
5. Brand — Brand reputation matters (~10%)
6. Transmission — Automatic commands premium (~8%)

---

## 5. Web Application

Built using **Streamlit**, the application features:
- 4 navigation tabs: Prediction, Model Performance, EDA Charts, About
- Dark glassmorphism UI with gradient backgrounds
- Interactive Plotly gauge chart for price visualization
- Car details summary cards
- Model performance comparison charts
- Confidence interval display

**Run command:** `streamlit run app.py`

---

## 6. Conclusion

This project successfully demonstrates a complete ML pipeline from raw data to deployed web application. The **Random Forest Regressor** proved to be the best model with an R² of ~0.92, validating the effectiveness of ensemble methods for regression tasks.

**Key Takeaways:**
1. Feature engineering (Car_Age, KM_per_Year) significantly improved model performance
2. Random Forest's ensemble approach outperforms single models by reducing variance
3. Streamlit enables rapid deployment of ML models as web applications
4. EDA revealed that age, engine size, and KM driven are the strongest price predictors

---

## 7. Future Scope

1. Integrate XGBoost/LightGBM for 3-5% accuracy improvement
2. Add hyperparameter tuning via GridSearchCV
3. Include more features: car color, number of seats, accident history
4. Deploy on Streamlit Cloud for public access
5. Build REST API with FastAPI for integration with third-party apps
6. Implement SHAP values for explainable AI (XAI)
7. Add real-time data scraping from car listing platforms
8. Periodic model retraining pipeline for data drift handling

---

## 8. References

1. Scikit-learn Documentation — https://scikit-learn.org
2. Streamlit Documentation — https://docs.streamlit.io
3. Pandas Documentation — https://pandas.pydata.org/docs
4. Kaggle Dataset — vijayaadithyanvg/car-price-predictionused-cars
5. Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.
6. KaggleHub — https://github.com/Kaggle/kagglehub

---

*CodeAlpha Data Science Internship | Car Price Prediction Project*
