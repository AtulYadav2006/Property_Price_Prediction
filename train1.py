import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib 
# Load the dataset
df = pd.read_csv('data/property.csv')
print(df.head())
# Separate features and target
X = df.drop(columns=["Price"])   # corrected spelling
features_names=X.columns.to_list()
print("features used for traning :",features_names)
y = df['Price']

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

joblib.dump(model,'model.joblib')
joblib.dump(scaler,'scaler.joblib')
joblib.dump(features_names,'features_names.joblib')


# Predict and evaluate
y_pred = model.predict(X_test_scaled)
print("MAE:", mean_absolute_error(y_test, y_pred))


area=float(input(" Enter the Arareaea of property"))
bedrooms=float(input(" Enter the bedrooms of property"))
age=float(input(" Enter the age of property"))
print("hello 1")
new_data={
'Area':area,
'Bedrooms':bedrooms,
'Age':age

 }
new_df=pd.DataFrame([new_data])


new_df_scaled=scaler.transform(new_df)
predicted_price =model.predict(new_df_scaled)
print(f"The predicted price of the proprerty is:,${predicted_price[0]:,.2f}")