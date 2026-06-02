# =============================================================================
# Car Price Prediction - Prediction Module
# Author: CodeAlpha Internship Project
# Description: Standalone prediction system for predicting car prices
# =============================================================================

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CarPricePredictor Class
# ─────────────────────────────────────────────

class CarPricePredictor:
    """
    A class to predict the selling price of a used car.

    Attributes:
        model         : Trained ML model
        scaler        : Fitted StandardScaler
        label_encoders: Dict of fitted LabelEncoders per categorical column
        feature_cols  : List of feature column names (in order)
        metadata      : Model performance metadata
    """

    MODEL_DIR = 'models'

    def __init__(self):
        self.model          = None
        self.scaler         = None
        self.label_encoders = None
        self.feature_cols   = None
        self.metadata       = None
        self._load_artifacts()

    # ── Load saved artifacts ──────────────────────────────────────────────
    def _load_artifacts(self):
        """Load pre-trained model and preprocessing objects from disk."""
        required = ['best_model.pkl', 'scaler.pkl',
                    'label_encoders.pkl', 'feature_cols.pkl']
        missing = [f for f in required
                   if not os.path.exists(os.path.join(self.MODEL_DIR, f))]

        if missing:
            raise FileNotFoundError(
                f"Missing model files: {missing}\n"
                "Please run  python train_model.py  first."
            )

        self.model          = joblib.load(os.path.join(self.MODEL_DIR, 'best_model.pkl'))
        self.scaler         = joblib.load(os.path.join(self.MODEL_DIR, 'scaler.pkl'))
        self.label_encoders = joblib.load(os.path.join(self.MODEL_DIR, 'label_encoders.pkl'))
        self.feature_cols   = joblib.load(os.path.join(self.MODEL_DIR, 'feature_cols.pkl'))

        meta_path = os.path.join(self.MODEL_DIR, 'model_metadata.json')
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                self.metadata = json.load(f)

    # ── Safe label encoding ───────────────────────────────────────────────
    def _encode_label(self, col: str, value: str) -> int:
        """Encode a categorical value; return 0 for unseen categories."""
        le = self.label_encoders.get(col)
        if le is None:
            return 0
        try:
            return int(le.transform([str(value)])[0])
        except ValueError:
            # Unseen category → use most-common (index 0)
            return 0

    # ── Build feature vector ──────────────────────────────────────────────
    def _build_features(self,
                        brand: str,
                        year: int,
                        fuel_type: str,
                        seller_type: str,
                        transmission: str,
                        owner: str,
                        km_driven: float,
                        mileage: float,
                        engine: float,
                        max_power: float = None) -> pd.DataFrame:
        """
        Construct a single-row feature DataFrame matching training schema.

        Parameters
        ----------
        brand        : str   – Car brand (e.g. 'Hyundai')
        year         : int   – Manufacturing year (e.g. 2020)
        fuel_type    : str   – Fuel type ('Petrol', 'Diesel', 'CNG', 'Electric')
        seller_type  : str   – Seller type ('Individual', 'Dealer', etc.)
        transmission : str   – 'Manual' or 'Automatic'
        owner        : str   – Ownership order ('First Owner', etc.)
        km_driven    : float – Total KM driven
        mileage      : float – Mileage in km/l
        engine       : float – Engine displacement in cc
        max_power    : float – Max power in bhp (optional, estimated if None)

        Returns
        -------
        pd.DataFrame – One-row feature DataFrame
        """
        car_age    = 2024 - int(year)
        km_per_yr  = km_driven / max(car_age, 1)
        if max_power is None:
            max_power = engine * 0.065   # rough estimate

        row = {
            'Brand_enc':        self._encode_label('Brand', brand),
            'Year':             int(year),
            'Car_Age':          car_age,
            'Km_Driven':        float(km_driven),
            'KM_per_Year':      round(km_per_yr, 1),
            'Fuel_Type_enc':    self._encode_label('Fuel_Type', fuel_type),
            'Seller_Type_enc':  self._encode_label('Seller_Type', seller_type),
            'Transmission_enc': self._encode_label('Transmission', transmission),
            'Owner_enc':        self._encode_label('Owner', owner),
            'Mileage':          float(mileage),
            'Engine':           float(engine),
            'Max_Power':        float(max_power),
            # Car_Name_enc may exist in some training runs
            'Car_Name_enc':     0,
        }

        # Keep only features used during training
        df_row = pd.DataFrame([row])
        cols   = [c for c in self.feature_cols if c in df_row.columns]
        df_row = df_row[cols]

        return df_row

    # ── Public predict method ─────────────────────────────────────────────
    def predict(self,
                brand: str,
                year: int,
                fuel_type: str,
                transmission: str,
                km_driven: float,
                mileage: float,
                engine: float,
                seller_type: str = 'Individual',
                owner: str = 'First Owner',
                max_power: float = None) -> dict:
        """
        Predict the selling price of a used car.

        Returns
        -------
        dict with keys:
            'predicted_price'   : float  – predicted price in ₹
            'price_formatted'   : str    – formatted price string
            'price_lakhs'       : float  – price in lakhs
            'confidence_range'  : tuple  – (low, high) 95% CI estimate
        """
        df_input  = self._build_features(
            brand=brand,
            year=year,
            fuel_type=fuel_type,
            seller_type=seller_type,
            transmission=transmission,
            owner=owner,
            km_driven=km_driven,
            mileage=mileage,
            engine=engine,
            max_power=max_power,
        )
        X_scaled = self.scaler.transform(df_input)
        price    = float(self.model.predict(X_scaled)[0])
        price    = max(price, 10000)   # floor

        rmse = self.metadata['rmse'] if self.metadata else price * 0.15
        low  = max(price - rmse, 10000)
        high = price + rmse

        return {
            'predicted_price':  price,
            'price_formatted':  self._format_price(price),
            'price_lakhs':      round(price / 1e5, 2),
            'confidence_range': (round(low), round(high)),
        }

    @staticmethod
    def _format_price(price: float) -> str:
        """Format price in Indian number system."""
        price = int(round(price))
        if price >= 10_000_000:
            return f"₹{price/10_000_000:.2f} Cr"
        elif price >= 100_000:
            return f"₹{price/100_000:.2f} Lakh"
        else:
            s = str(price)
            # Indian comma formatting
            result = s[-3:]
            s = s[:-3]
            while len(s) > 2:
                result = s[-2:] + ',' + result
                s = s[:-2]
            if s:
                result = s + ',' + result
            return f"₹{result}"

    # ── Model info ────────────────────────────────────────────────────────
    def model_info(self) -> str:
        """Return a formatted string of model performance metrics."""
        if not self.metadata:
            return "No metadata available."
        return (
            f"Model    : {self.metadata.get('best_model_name', 'N/A')}\n"
            f"R² Score : {self.metadata.get('r2_score', 0):.4f}\n"
            f"MAE      : ₹{self.metadata.get('mae', 0):,.0f}\n"
            f"RMSE     : ₹{self.metadata.get('rmse', 0):,.0f}"
        )

    # ── Available options ─────────────────────────────────────────────────
    def get_brands(self) -> list:
        le = self.label_encoders.get('Brand')
        if le:
            return sorted(le.classes_.tolist())
        return ['Maruti', 'Hyundai', 'Honda', 'Toyota', 'Ford',
                'Tata', 'Mahindra', 'Kia', 'Volkswagen', 'Renault']

    def get_fuel_types(self) -> list:
        le = self.label_encoders.get('Fuel_Type')
        if le:
            return sorted(le.classes_.tolist())
        return ['CNG', 'Diesel', 'Electric', 'Petrol']

    def get_transmission_types(self) -> list:
        le = self.label_encoders.get('Transmission')
        if le:
            return sorted(le.classes_.tolist())
        return ['Automatic', 'Manual']

    def get_owner_types(self) -> list:
        le = self.label_encoders.get('Owner')
        if le:
            return sorted(le.classes_.tolist())
        return ['First Owner', 'Second Owner', 'Third Owner',
                'Fourth & Above Owner']

    def get_seller_types(self) -> list:
        le = self.label_encoders.get('Seller_Type')
        if le:
            return sorted(le.classes_.tolist())
        return ['Dealer', 'Individual', 'Trustmark Dealer']


# ─────────────────────────────────────────────
# CLI Demo
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("  CAR PRICE PREDICTION — Prediction Module")
    print("=" * 60)

    predictor = CarPricePredictor()

    print("\n── Model Info ──────────────────────────────────────")
    print(predictor.model_info())

    # ── Example 1: Hyundai 2020 Petrol Manual ──
    print("\n── Example 1 ───────────────────────────────────────")
    result1 = predictor.predict(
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
    print(f"  Brand        : Hyundai")
    print(f"  Year         : 2020")
    print(f"  Fuel Type    : Petrol")
    print(f"  Transmission : Manual")
    print(f"  KM Driven    : 45,000")
    print(f"  Mileage      : 18 km/l")
    print(f"  Engine       : 1197 cc")
    print(f"\n  ✅ Predicted Price : {result1['price_formatted']}")
    print(f"     In Lakhs        : ₹{result1['price_lakhs']} Lakh")
    low, high = result1['confidence_range']
    print(f"     Confidence Range: ₹{low:,} – ₹{high:,}")

    # ── Example 2: Toyota 2018 Diesel Automatic ──
    print("\n── Example 2 ───────────────────────────────────────")
    result2 = predictor.predict(
        brand        = 'Toyota',
        year         = 2018,
        fuel_type    = 'Diesel',
        transmission = 'Automatic',
        km_driven    = 80000,
        mileage      = 15.0,
        engine       = 2494,
        seller_type  = 'Dealer',
        owner        = 'Second Owner',
    )
    print(f"  Brand        : Toyota")
    print(f"  Year         : 2018")
    print(f"  Fuel Type    : Diesel")
    print(f"  Transmission : Automatic")
    print(f"  KM Driven    : 80,000")
    print(f"  Mileage      : 15 km/l")
    print(f"  Engine       : 2494 cc")
    print(f"\n  ✅ Predicted Price : {result2['price_formatted']}")
    print(f"     In Lakhs        : ₹{result2['price_lakhs']} Lakh")
    low, high = result2['confidence_range']
    print(f"     Confidence Range: ₹{low:,} – ₹{high:,}")

    print("\n" + "=" * 60)
    print("  Available Brands    :", predictor.get_brands())
    print("  Available Fuels     :", predictor.get_fuel_types())
    print("  Transmission Types  :", predictor.get_transmission_types())
    print("=" * 60)
