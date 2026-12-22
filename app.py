from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="HomeValue | House Price Predictor", page_icon="🏡", layout="wide")
FEATURES = ["MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup","Latitude","Longitude"]
TARGET = "MedHouseVal"
DATA_PATH = Path(__file__).resolve().parent / "housing.csv"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:#f5f7fb}
[data-testid="stSidebar"]{background:#101d35}
[data-testid="stSidebar"] *{color:#eef3ff!important}
.hero{padding:1.6rem 1.8rem;border-radius:20px;background:linear-gradient(120deg,#142744,#245b79 60%,#328b91);color:white;margin-bottom:1.2rem}
.hero h1{font-family:Manrope,sans-serif;font-size:2.1rem;font-weight:800;margin:0 0 .4rem;color:white}
.hero p{color:#dcebf4;margin:0}
.result{background:linear-gradient(135deg,#e7f7f3,#f4fbfa);border:1px solid #c9e9df;border-radius:18px;padding:1.4rem}
div[data-testid="stMetric"]{background:white;padding:14px 16px;border:1px solid #e8edf4;border-radius:14px}
.stButton>button{border-radius:10px;min-height:2.8rem;font-weight:700}
h1,h2,h3{font-family:Manrope,sans-serif}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError("housing.csv must be in the same folder as app.py.")
    df = pd.read_csv(DATA_PATH)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError("housing.csv is missing columns: " + ", ".join(missing))
    df = df[FEATURES + [TARGET]].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 20:
        raise ValueError("At least 20 complete dataset rows are required.")
    return df

@st.cache_resource
def train_model():
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df[TARGET], test_size=.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {"mae":mean_absolute_error(y_test,pred),"rmse":np.sqrt(mean_squared_error(y_test,pred)),"r2":r2_score(y_test,pred)}
    comparison = pd.DataFrame({"Actual":y_test.to_numpy()*100000,"Predicted":pred*100000})
    return model, df, metrics, comparison

def usd(value):
    return "$" + format(value, ",.0f")

try:
    model, data, metrics, comparison = train_model()
except Exception as exc:
    st.error("The application could not load the dataset or train its model.")
    st.exception(exc)
    st.info("Confirm housing.csv and requirements.txt are committed alongside app.py.")
    st.stop()

with st.sidebar:
    st.markdown("## 🏡 HomeValue")
    st.caption("CALIFORNIA REAL ESTATE INTELLIGENCE")
    page = st.radio("WORKSPACE", ["Price estimator","Market insights","About the model"])
    st.divider()
    st.caption("MODEL STATUS")
    st.success("Model trained and ready")
    st.caption(f"{len(data):,} cleaned records")
    st.caption("Linear Regression · California Housing")

st.markdown('<div class="hero"><h1>Understand your home’s value.</h1><p>Explore California housing data and estimate property value with machine learning.</p></div>', unsafe_allow_html=True)

if page == "Price estimator":
    st.subheader("Property details")
    st.write("Enter characteristics of a California housing district to generate an estimate.")
    with st.form("prediction_form"):
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("#### 🏠 Home characteristics")
            income = st.number_input("Median household income (× $10,000)", .5, 15.0, 5.0, .1, help="Income is stored in units of $10,000.")
            age = st.slider("Median house age (years)", 1, 52, 20)
            rooms = st.number_input("Average rooms per household", 1.0, 20.0, 5.0, .1)
            bedrooms = st.number_input("Average bedrooms per household", .5, 10.0, 1.0, .1)
        with right:
            st.markdown("#### 📍 District & location")
            population = st.number_input("District population", 1, 50000, 1000, 100)
            occupancy = st.number_input("Average occupants per household", .5, 20.0, 3.0, .1)
            latitude = st.number_input("Latitude", 32.5, 42.0, 34.05, .01)
            longitude = st.number_input("Longitude", -124.5, -114.0, -118.25, .01)
        submitted = st.form_submit_button("✨ Estimate property value", type="primary", use_container_width=True)
    if submitted:
        if bedrooms > rooms:
            st.error("Average bedrooms cannot be greater than average rooms.")
        else:
            row = pd.DataFrame([{"MedInc":income,"HouseAge":age,"AveRooms":rooms,"AveBedrms":bedrooms,"Population":population,"AveOccup":occupancy,"Latitude":latitude,"Longitude":longitude}], columns=FEATURES)
            estimate = max(0.0, float(model.predict(row)[0]) * 100000)
            st.markdown("---")
            st.markdown("### Your estimated value")
            st.markdown(f'<div class="result"><div style="color:#64748b">MODEL ESTIMATE</div><div style="font-size:2.5rem;font-weight:800;color:#116b58">{usd(estimate)}</div><div style="color:#64748b">Estimated median district house value · USD</div></div>', unsafe_allow_html=True)
            st.caption("Historical district-level estimate, not a formal appraisal or guaranteed sale price.")
    st.markdown("---")
    st.subheader("Model at a glance")
    a,b,c = st.columns(3)
    a.metric("R² score",f"{metrics['r2']:.3f}")
    b.metric("Mean absolute error",usd(metrics["mae"]*100000))
    c.metric("Records used",f"{len(data):,}")

elif page == "Market insights":
    st.subheader("California housing snapshot")
    a,b,c,d = st.columns(4)
    a.metric("Housing districts",f"{len(data):,}")
    b.metric("Average median value",usd(data[TARGET].mean()*100000))
    c.metric("Median household income",usd(data["MedInc"].median()*10000))
    d.metric("Average house age",f"{data['HouseAge'].mean():.1f} yrs")
    l,r = st.columns(2, gap="large")
    with l:
        st.markdown("#### Income and house value")
        fig = px.scatter(data.sample(min(2500,len(data)),random_state=42),x="MedInc",y=TARGET,opacity=.45,color=TARGET,color_continuous_scale="Teal",labels={"MedInc":"Median income (× $10,000)",TARGET:"Median value (× $100,000)"})
        fig.update_layout(height=380,margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(fig,use_container_width=True)
    with r:
        st.markdown("#### House value distribution")
        fig = px.histogram(data,x=TARGET,nbins=35,color_discrete_sequence=["#2c8b83"],labels={TARGET:"Median value (× $100,000)"})
        fig.update_layout(height=380,margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(fig,use_container_width=True)
    st.markdown("#### Geographic distribution")
    geo = data.sample(min(3000,len(data)),random_state=42)
    fig = px.scatter(geo,x="Longitude",y="Latitude",color=TARGET,size="Population",size_max=9,opacity=.65,color_continuous_scale="Viridis",labels={TARGET:"Median value (× $100,000)"})
    fig.update_layout(height=470,margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig,use_container_width=True)
    with st.expander("Preview dataset"):
        st.dataframe(data.head(100),use_container_width=True)

else:
    st.subheader("How the prediction works")
    st.write("A Linear Regression model is trained on the included California Housing dataset. Eight district-level features are used to estimate median house value.")
    a,b,c = st.columns(3)
    a.metric("R² score",f"{metrics['r2']:.3f}")
    b.metric("MAE",usd(metrics["mae"]*100000))
    c.metric("RMSE",usd(metrics["rmse"]*100000))
    st.markdown("#### Actual vs predicted values")
    fig = px.scatter(comparison.sample(min(1800,len(comparison)),random_state=42),x="Actual",y="Predicted",opacity=.5,labels={"Actual":"Actual value (USD)","Predicted":"Predicted value (USD)"})
    low = min(comparison["Actual"].min(),comparison["Predicted"].min())
    high = max(comparison["Actual"].max(),comparison["Predicted"].max())
    fig.add_shape(type="line",x0=low,y0=low,x1=high,y1=high,line=dict(dash="dash",color="#e07a5f"))
    fig.update_layout(height=440,margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("#### Features used")
    st.dataframe(pd.DataFrame({"Feature":FEATURES,"Description":["Median household income (× $10,000)","Median house age in years","Average rooms per household","Average bedrooms per household","District population","Average occupants per household","District latitude","District longitude"]}),hide_index=True,use_container_width=True)

st.markdown("---")
st.caption("HomeValue · Educational machine-learning project · Not a professional appraisal or financial advice.")
