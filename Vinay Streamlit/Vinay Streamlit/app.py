# Import libraries
import streamlit as st
import numpy as np
import pickle

# Load trained model and scaler
model = pickle.load(open('best_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Title
st.title("Airline Passenger Satisfaction Prediction")

st.write("Enter passenger details to predict satisfaction level")


# USER INPUTS

# Categorical Inputs
gender = st.selectbox("Gender", ["Male", "Female"])
customer_type = st.selectbox("Customer Type", ["Loyal Customer", "disloyal Customer"])
travel_type = st.selectbox("Type of Travel", ["Business travel", "Personal Travel"])
travel_class = st.selectbox("Class", ["Eco", "Eco Plus", "Business"])

# Numerical Inputs
age = st.slider("Age", 10, 80, 30)
flight_distance = st.slider("Flight Distance", 50, 5000, 1000)

inflight_wifi = st.slider("Inflight Wifi Service (1-5)", 1, 5, 3)
departure_arrival_time = st.slider("Departure/Arrival Time Convenient (1-5)", 1, 5, 3)
ease_online_booking = st.slider("Ease of Online Booking (1-5)", 1, 5, 3)
gate_location = st.slider("Gate Location (1-5)", 1, 5, 3)
food_drink = st.slider("Food and Drink (1-5)", 1, 5, 3)
online_boarding = st.slider("Online Boarding (1-5)", 1, 5, 3)
seat_comfort = st.slider("Seat Comfort (1-5)", 1, 5, 3)
inflight_entertainment = st.slider("Inflight Entertainment (1-5)", 1, 5, 3)
onboard_service = st.slider("On-board Service (1-5)", 1, 5, 3)
leg_room = st.slider("Leg Room Service (1-5)", 1, 5, 3)
baggage_handling = st.slider("Baggage Handling (1-5)", 1, 5, 3)
checkin_service = st.slider("Check-in Service (1-5)", 1, 5, 3)
inflight_service = st.slider("Inflight Service (1-5)", 1, 5, 3)
cleanliness = st.slider("Cleanliness (1-5)", 1, 5, 3)

departure_delay = st.slider("Departure Delay (Minutes)", 0, 500, 10)
arrival_delay = st.slider("Arrival Delay (Minutes)", 0, 500, 10)


# ENCODING INPUTS


# Encoding manually 
gender = 1 if gender == "Male" else 0
customer_type = 1 if customer_type == "Loyal Customer" else 0
travel_type = 1 if travel_type == "Personal Travel" else 0

class_mapping = {"Eco": 0, "Eco Plus": 1, "Business": 2}
travel_class = class_mapping[travel_class]


# FEATURE ENGINEERING
total_delay = departure_delay + arrival_delay

service_score = (
    inflight_wifi +
    seat_comfort +
    inflight_entertainment +
    cleanliness
)


# FINAL INPUT ARRAY
input_data = np.array([[
    gender,
    customer_type,
    age,
    travel_type,
    travel_class,
    flight_distance,
    inflight_wifi,
    departure_arrival_time,
    ease_online_booking,
    gate_location,
    food_drink,
    online_boarding,
    seat_comfort,
    inflight_entertainment,
    onboard_service,
    leg_room,
    baggage_handling,
    checkin_service,
    inflight_service,
    cleanliness,
    departure_delay,
    arrival_delay,
    total_delay,
    service_score
]])

# Scale input
input_data_scaled = scaler.transform(input_data)


# PREDICTION
if st.button("Predict Satisfaction"):

    prediction = model.predict(input_data_scaled)

    if prediction[0] == 1:
        st.success(" Passenger is SATISFIED")
    else:
        st.error(" Passenger is NOT SATISFIED")