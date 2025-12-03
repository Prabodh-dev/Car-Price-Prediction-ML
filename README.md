# Car Price Prediction using Polynomial Regression

A simple end-to-end Machine Learning project that predicts **used car price based on its age** using **Polynomial Regression**.

This project is designed as a beginner-friendly ML project to understand:

- Regression
- Polynomial features
- Train/test split
- Model evaluation (MSE, R²)
- Saving/loading models
- Building a small CLI prediction tool

---

## 🧠 Problem Statement

Given a car's **Age (in years)**, predict its **Price (in lakhs)**.

The relationship between age and price is **non-linear** (price drops faster initially, then slows), making it a good use case for **Polynomial Regression** instead of simple Linear Regression.

---

## 📂 Project Structure

```text
car-price-polynomial-regression/
├─ data/
│  └─ car_prices.csv
├─ models/
│  └─ car_price_poly.pkl      # saved after training
├─ src/
│  ├─ train.py                # train & evaluate model
│  └─ predict.py              # CLI prediction script
├─ README.md
└─ requirements.txt
```
