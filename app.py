from flask import Flask, render_template,request,jsonify
import pandas
import joblib
import os

app=Flask(__name__)


MODEL_PATH="model.joblib"
SCALER_PATH="scaler.joblib"
FEATS_PATH="features_name.joblib"

model =joblib.load(MODEL_PATH)
scaler=joblib.load(SCALER_PATH)
feature_names=joblib.load(FEATS_PATH)

def predict_prise(payload):
    row=pd.Dataframe([payload])[feature_names]
    row_scaled =scaler.transform(row)
    return float(model.predict{row_scaled}[0])


@app.route("/",methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict",methods=["POST"])
def predict():
    try:

        area= float(request,from.get['Area',""])