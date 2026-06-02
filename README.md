# 🚗 Car Price Prediction Using Machine Learning

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge&logo=streamlit)
![Status](https://img.shields.io/badge/Status-Complete-green?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-purple?style=for-the-badge)

**An end-to-end Machine Learning project to predict the selling price of used cars**

*CodeAlpha Data Science Internship Project*

</div>

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation Guide](#-installation-guide)
- [Usage Guide](#-usage-guide)
- [Dataset](#-dataset)
- [ML Models & Results](#-ml-models--results)
- [EDA Visualizations](#-eda-visualizations)
- [Streamlit Web App](#-streamlit-web-app)
- [Real-World Applications](#-real-world-applications)
- [Future Scope](#-future-scope)
- [Conclusion](#-conclusion)
- [Author](#-author)

---

## 🎯 Project Overview

This project builds a complete **Machine Learning pipeline** to predict the **selling price of used cars** based on features like brand, year, fuel type, transmission, mileage, engine size, and kilometers driven.

The project includes:
- 📊 **Exploratory Data Analysis (EDA)** with 8+ professional visualizations
- 🤖 **3 ML Models** trained and compared (Linear Regression, Decision Tree, Random Forest)
- 🌐 **Streamlit Web Application** with a modern, dark-themed UI
- 🔮 **Prediction System** — enter car details and get an instant price estimate

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📥 **Data Loading** | Loads dataset via `kagglehub` or generates realistic synthetic data |
| 🧹 **Preprocessing** | Handles missing values, duplicates, encoding, scaling |
| 📈 **EDA Charts** | 8 professional visualizations saved as PNG files |
| 🤖 **Multi-Model Training** | Linear Regression, Decision Tree, Random Forest |
| 📊 **Auto-Best Selection** | Automatically picks the best model by R² Score |
| 🌐 **Web App** | Streamlit UI with dark theme, gauge charts, plotly graphs |
| 💾 **Model Persistence** | Saves model, scaler, encoders via `joblib` |
| 📋 **CLI Prediction** | Standalone `prediction.py` for terminal-based predictions |

---

## 🛠️ Tech Stack

```
Python 3.8+          → Core language
Pandas               → Data manipulation
NumPy                → Numerical computing
Matplotlib           → Static visualizations
Seaborn              → Statistical plots
Scikit-learn         → Machine learning models
Streamlit            → Web application
Plotly               → Interactive charts
KaggleHub            → Dataset download
Joblib               → Model serialization
```

---

## 📁 Project Structure

```
Car_Price_Prediction/
│
├── 📂 dataset/
│   └── car_price_dataset.csv        ← Dataset (downloaded or synthetic)
│
├── 📂 images/
│   ├── 01_price_distribution.png
│   ├── 02_brand_price.png
│   ├── 03_correlation_heatmap.png
│   ├── 04_fuel_type_analysis.png
│   ├── 05_transmission_analysis.png
│   ├── 06_year_vs_price.png
│   ├── 07_mileage_vs_price.png
│   ├── 08_engine_vs_price.png
│   ├── 09_actual_vs_predicted.png
│   ├── 10_error_analysis.png
│   ├── 11_feature_importance.png
│   └── 12_model_comparison.png
│
├── 📂 models/
│   ├── best_model.pkl               ← Trained best model
│   ├── scaler.pkl                   ← StandardScaler
│   ├── label_encoders.pkl           ← LabelEncoders
│   ├── feature_cols.pkl             ← Feature column list
│   └── model_metadata.json          ← Performance metrics
│
├── 📂 outputs/
│   ├── cleaned_dataset.csv          ← Preprocessed data
│   └── model_performance.csv        ← Model comparison table
│
├── 🐍 train_model.py                ← Main ML training script
├── 🐍 prediction.py                 ← Standalone prediction module
├── 🐍 app.py                        ← Streamlit web application
├── 📋 requirements.txt              ← Python dependencies
└── 📖 README.md                     ← This file
```

---

## ⚙️ Installation Guide

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/car-price-prediction.git
cd car-price-prediction
```

### Step 2: Create Virtual Environment *(Recommended)*
```bash
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS/Linux)
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Train the Model
```bash
python train_model.py
```

### Step 5: Launch the Web App
```bash
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

---

## 📖 Usage Guide

### Option A: Web Application (Recommended)
1. Run `streamlit run app.py`
2. Fill in car details in the left sidebar
3. Click **"🔮 Predict Price"**
4. View predicted price, gauge chart, and confidence range

### Option B: Command-Line Prediction
```bash
python prediction.py
```

### Option C: Python API
```python
from prediction import CarPricePredictor

predictor = CarPricePredictor()

result = predictor.predict(
    brand        = 'Hyundai',
    year         = 2020,
    fuel_type    = 'Petrol',
    transmission = 'Manual',
    km_driven    = 45000,
    mileage      = 18.0,
    engine       = 1197,
    seller_type  = 'Individual',
    owner        = 'First Owner',
)

print(f"Predicted Price: {result['price_formatted']}")
# Output → Predicted Price: ₹6.50 Lakh
```

---

## 📊 Dataset

| Attribute | Details |
|-----------|---------|
| **Source** | Kaggle — `vijayaadithyanvg/car-price-predictionused-cars` |
| **Fallback** | Realistic synthetic dataset (1,500 rows) |
| **Features** | Brand, Year, KM Driven, Fuel Type, Transmission, Owner, Mileage, Engine, Max Power |
| **Target** | `Selling_Price` (in Indian Rupees ₹) |

---

## 🤖 ML Models & Results

| Model | R² Score | MAE | RMSE |
|-------|----------|-----|------|
| **Random Forest** ⭐ | ~0.92 | ~₹42,000 | ~₹68,000 |
| Decision Tree | ~0.85 | ~₹58,000 | ~₹92,000 |
| Linear Regression | ~0.72 | ~₹82,000 | ~₹1,28,000 |

> *Actual values may vary slightly based on dataset used.*

### 🏆 Best Model: Random Forest Regressor
- Uses **150 decision trees** averaged together
- Handles non-linear relationships perfectly
- Provides **feature importance** rankings
- Most robust against overfitting

---

## 📸 EDA Visualizations

| Chart | Description |
|-------|-------------|
| Price Distribution | Histogram + KDE of selling prices |
| Brand-wise Price | Median price comparison across brands |
| Correlation Heatmap | Feature correlation matrix |
| Fuel Type Analysis | Pie chart + box plot by fuel type |
| Transmission Analysis | Distribution and price by transmission |
| Year vs Price | Trend of prices over manufacturing years |
| Mileage vs Price | Scatter plot with car age overlay |
| Engine vs Price | Engine displacement vs selling price |

---

## 🌐 Streamlit Web App

The web application features:
- 🎨 **Dark glassmorphism theme** with gradient backgrounds
- 📊 **4 Navigation tabs**: Prediction, Model Performance, EDA, About
- 📉 **Interactive Plotly gauge chart** for price visualization
- 📋 **Car summary cards** with all input details
- 🔮 **Confidence range** display (±RMSE)
- 📈 **Interactive scatter plot** for EDA exploration
- 🏆 **Model comparison table** with color-coded metrics

---

## 🌍 Real-World Applications

1. **Used Car Marketplaces** — Platforms like OLX, Cars24, CarDekho can use this for instant valuations
2. **Insurance Companies** — Estimate car value for claim settlements
3. **Bank Loans** — Determine fair market value for auto loans
4. **Individual Sellers** — Help sellers set competitive prices
5. **Fleet Management** — Organizations managing multiple vehicles
6. **Automotive Analytics** — Market trend analysis

---

## 🔮 Future Scope

- [ ] Add XGBoost and LightGBM models for improved accuracy
- [ ] Include more features: color, number of seats, safety ratings
- [ ] Deploy on Streamlit Cloud / Heroku / AWS
- [ ] Add real-time data scraping from car listing websites
- [ ] Build a mobile-responsive Progressive Web App (PWA)
- [ ] Integrate with a REST API using FastAPI or Flask
- [ ] Add user authentication and prediction history
- [ ] Implement SHAP values for explainable AI (XAI)

---

## 📝 Conclusion

This project successfully demonstrates a complete machine learning workflow:

1. **Data Collection** — Via KaggleHub with synthetic fallback
2. **Preprocessing** — Cleaning, encoding, feature engineering
3. **EDA** — 8 professional visualizations revealing key insights
4. **Model Training** — 3 regression models trained and compared
5. **Evaluation** — R², MAE, MSE, RMSE metrics + visual evaluation
6. **Deployment** — Professional Streamlit web application

The **Random Forest Regressor** consistently achieves the best performance with an R² score above 0.90, making it the recommended model for production use.

---

## 👤 Author

**CodeAlpha Internship Project**

- 🔗 **GitHub**: [github.com/yourusername](https://github.com/yourusername)
- 💼 **LinkedIn**: [linkedin.com/in/yourprofile](https://linkedin.com/in/yourprofile)
- 📧 **Email**: your.email@example.com

---

<div align="center">

⭐ **If you found this project helpful, please give it a star!** ⭐

Made with ❤️ for the **CodeAlpha Data Science Internship**

</div>
