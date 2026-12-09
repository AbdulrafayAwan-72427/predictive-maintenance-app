<div align="center">

# 🏭 Industrial Equipment Failure Predictor

### Predict mechanical equipment failure from operational sensor telemetry

[![Live App](https://img.shields.io/badge/▶_Live_App-Streamlit-08746B?style=for-the-badge)](https://predictive-maintenance-app-e5l5xlrzb2kxr48lggepue.streamlit.app/)
![Python](https://img.shields.io/badge/Python-2464A4&logo=python&logoColor=white?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E&logo=scikitlearn&logoColor=white?style=for-the-badge)
[![License MIT](https://img.shields.io/badge/License-MIT-AC592E?style=for-the-badge)](LICENSE)

</div>

---

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://predictive-maintenance-app-e5l5xlrzb2kxr48lggepue.streamlit.app/)

An end-to-end Machine Learning web application designed to predict mechanical equipment failure using operational sensor telemetry. Built to address severe class imbalance via SMOTE and optimize recall using custom Precision-Recall threshold tuning.

## 🌐 Live Demo
You can test the live application here: [Predictive Maintenance App](https://predictive-maintenance-app-e5l5xlrzb2kxr48lggepue.streamlit.app/)

## Project Structure
predictive-maintenance-app/
├── data/
│   └── ai4i2020.csv
├── maintenance_model.pkl
├── scaler.pkl
├── optimal_threshold.pkl
├── train.py
├── app.py
└── requirements.txt

## How to Run Locally

1. Clone the repository and install dependencies:
   ```bash
   pip install -r requirements.txt

---

## 📜 License

This project is released under the **[MIT License](LICENSE)**.

You are welcome to use, copy, modify and share this project — **but credit is
required**: the copyright notice **"Copyright (c) 2026 Abdul Rafay Awan"** and the
license notice must be included in all copies or substantial portions of the
software. Please also link back to this repository when you build on it.
