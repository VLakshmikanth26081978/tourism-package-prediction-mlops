
import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Visit with Us | Tourism Package Predictor", page_icon="✈️", layout="centered")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_tourism_model.joblib")

st.title("Visit with Us")
st.subheader("Wellness Tourism Package – Purchase Propensity")
st.write(
    "Estimate the likelihood that a customer will purchase the Wellness Tourism Package "
    "using customer profile information available before marketing outreach."
)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "The trained model is not available. Run the GitHub Actions pipeline first "
            "so that best_tourism_model.joblib is committed to the repository."
        )
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as error:
    st.error(str(error))
    st.stop()

with st.form("customer_details"):
    st.markdown("### Customer profile")
    age = st.number_input("Age", min_value=18, max_value=61, value=35, step=1)
    city_tier = st.selectbox("City Tier", options=[1, 2, 3], index=0)
    occupation = st.selectbox(
        "Occupation", options=["Salaried", "Small Business", "Large Business", "Free Lancer"]
    )
    gender = st.selectbox("Gender", options=["Male", "Female"])
    marital_status = st.selectbox("Marital Status", options=["Single", "Married", "Divorced"])
    designation = st.selectbox(
        "Designation", options=["Executive", "Manager", "Senior Manager", "AVP", "VP"]
    )
    monthly_income = st.number_input(
        "Monthly Income", min_value=1000, max_value=98678, value=22000, step=1000
    )

    st.markdown("### Travel preferences")
    persons_visiting = st.number_input(
        "Number of Persons Visiting (travel party)", min_value=1, max_value=5, value=2
    )
    children_visiting = st.number_input(
        "Number of Children Visiting (below age 5)", min_value=0, max_value=int(persons_visiting), value=0
    )
    property_star = st.selectbox("Preferred Property Star", options=[3, 4, 5], index=0)
    number_of_trips = st.number_input("Average Number of Trips per Year", min_value=1, max_value=22, value=3)
    passport = st.selectbox("Valid Passport", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    own_car = st.selectbox("Owns a Car", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

    submitted = st.form_submit_button("Predict Purchase Likelihood")

if submitted:
    adults_visiting = max(int(persons_visiting) - int(children_visiting), 0)
    input_df = pd.DataFrame([{
        "Age": age,
        "CityTier": city_tier,
        "Occupation": occupation,
        "Gender": gender,
        "NumberOfPersonVisiting": persons_visiting,
        "PreferredPropertyStar": property_star,
        "MaritalStatus": marital_status,
        "NumberOfTrips": number_of_trips,
        "Passport": passport,
        "OwnCar": own_car,
        "NumberOfChildrenVisiting": children_visiting,
        "Designation": designation,
        "MonthlyIncome": monthly_income,
        "AdultsVisiting": adults_visiting
    }])

    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0, 1])

    st.markdown("### Prediction result")
    st.metric("Purchase probability", f"{probability:.1%}")
    if prediction == 1:
        st.success("Likely buyer – consider prioritizing this customer for the campaign.")
    else:
        st.info("Less likely to purchase – consider standard marketing prioritization.")

    st.caption("This is a model estimate, not a guarantee of customer behaviour.")
    with st.expander("View submitted customer data"):
        st.dataframe(input_df, use_container_width=True)
