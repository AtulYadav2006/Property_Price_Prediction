print("hello atul")

import joblib
import pandas as pd

try:
    area = float(input("Enter area in square feet: "))
    bedrooms = int(input("Enter number of bedrooms: "))
    age = int(input("Enter age of house (in years): "))

    print("Loading model files...")
    model = joblib.load("data/model.joblib")
    scaler = joblib.load("data/scaler.joblib")
    feature_names = joblib.load("data/features_names.joblib")

    input_data = {
        'area': area,
        'Bedrooms': bedrooms,
        'Age': age
    }

    x_new = pd.DataFrame([input_data], columns=feature_names)
    x_new_scaled = scaler.transform(x_new)
    predicted_price = model.predict(x_new_scaled)

    print(f"\nPredicted price of the property is: ₹{predicted_price[0]:,.2f}")

except Exception as e:
    print("Error occurred:",e)