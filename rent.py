import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.title("🏠 Benin City Rent Price Predictor")
st.write("How much rent should this house cost per year?")

data = {
    'area_score': [3,3,3,3,2,2,2,2,1,1,1,1,3,2,1,3,2,1,3,2],
    'rooms':      [4,3,2,5,3,2,4,1,3,2,1,4,3,3,2,2,4,3,4,2],
    'bathrooms':  [4,3,2,5,2,1,3,1,2,1,1,2,3,2,1,2,3,2,4,1],
    'furnished':  [1,1,0,1,0,0,1,0,0,0,0,0,0,1,0,1,0,1,1,0],
    'water_light':[1,1,1,1,1,0,1,0,0,0,0,1,1,1,0,1,1,0,1,0],
    'rent': [1800000,1500000,900000,2500000,800000,450000,1100000,300000,
             600000,400000,250000,750000,1200000,950000,350000,1100000,
             1000000,650000,2000000,500000]
}

df = pd.DataFrame(data)

# Cleaning: critical thinking in code
df = df.dropna()
df = df.drop_duplicates()
df = df[df['rent'] < 5000000]

st.dataframe(df)

X = df[['area_score', 'rooms', 'bathrooms', 'furnished', 'water_light']]
y = df['rent']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

st.subheader("📊 Model Metrics")
st.write(f"MAE: ₦{mae:,.0f}")
st.write(f"RMSE: ₦{rmse:,.0f}")
st.write(f"R2 Score: {r2:.2f}")

st.subheader("🏠 Predict Rent")

area = st.selectbox("Area", ["GRA", "Ugbowo / Uselu", "Ikpoba Hill / Egor"])
rooms = st.slider("Rooms", 1, 5, 3)
bathrooms = st.slider("Bathrooms", 1, 5, 2)
furnished = st.selectbox("Furnished?", ["No", "Yes"])
water_light = st.selectbox("Good water & light?", ["No", "Yes"])

if st.button("Predict Rent"):
    area_score = {"GRA": 3, "Ugbowo / Uselu": 2, "Ikpoba Hill / Egor": 1}[area]
    furnished = 1 if furnished == "Yes" else 0
    water_light = 1 if water_light == "Yes" else 0

    house = [[area_score, rooms, bathrooms, furnished, water_light]]
    prediction = model.predict(house)[0]

    st.success(f"Predicted Rent: ₦{prediction:,.0f} / year")