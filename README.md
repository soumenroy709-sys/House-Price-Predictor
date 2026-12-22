# House Price Predictor

A California housing price prediction project built with Python, Pandas, NumPy, Scikit-learn and Streamlit.

## Run locally

1. Clone this repository: `git clone https://github.com/soumenroy709-sys/House-Price-Predictor.git`
2. Open the folder: `cd House-Price-Predictor`
3. Install dependencies: `pip install -r requirements.txt`
4. Start the app: `streamlit run app.py`

The app reads `housing.csv` from the same directory as `app.py`. Keep that dataset file in the repository.

## Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io/ with GitHub.
2. Choose **New app** and select this repository.
3. Select branch `feature/professional-streamlit-app` (or `main` after merging).
4. Set **Main file path** to `app.py`.
5. Select **Deploy**.

## Features

- Interactive property value estimator with input validation.
- California housing data overview and interactive charts.
- Model evaluation using R², MAE and RMSE.
- Actual-versus-predicted diagnostic chart.
- Streamlit layout for desktop and mobile.

## Dataset and interpretation

The included `housing.csv` contains the California Housing dataset. Its `MedHouseVal` target is measured in units of $100,000, so predictions and model errors are converted to USD for display.

This is an educational model using historical district-level data. It is not a professional appraisal, a guarantee of market value, or a substitute for current local market research.
