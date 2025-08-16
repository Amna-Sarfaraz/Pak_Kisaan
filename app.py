from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

model = joblib.load('crop_yield_model (1).pkl')

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        rainfall = float(request.form['Rainfall_mm'])
        temp = float(request.form['Temperature_Celsius'])
        days = float(request.form['Days_to_Harvest'])
  
        fert = request.form['Fertilizer_Used']
        irrig = request.form['Irrigation_Used']
        weather = request.form['Weather_Condition']
        region = request.form['Region']
        soil = request.form['Soil_Type']
        crop = request.form['Crop']


        input_dict = {
            'Rainfall_mm': rainfall,
            'Temperature_Celsius': temp,
            'Days_to_Harvest': days,
            'Fertilizer_Used_True': 1 if fert == 'True' else 0,
            'Irrigation_Used_True': 1 if irrig == 'True' else 0,
            'Weather_Condition_Sunny': 1 if weather == 'Sunny' else 0,
            'Region_South': 1 if region == 'South' else 0,
            'Region_West': 1 if region == 'West' else 0,
            'Soil_Type_Loam': 1 if soil == 'Loam' else 0,
            'Soil_Type_Peaty': 1 if soil == 'Peaty' else 0,
            'Soil_Type_Sandy': 1 if soil == 'Sandy' else 0,
        }
        for c in ['Cotton','Rice','Barley','Soybean','Wheat']:

          input_dict[f'Crop_{c}'] = 1 if crop == c else 0
        model_features = model.get_booster().feature_names
        for feature in model_features:
            if feature not in input_dict:
                input_dict[feature] = 0

        df_input = pd.DataFrame([input_dict])
        df_input = df_input[model_features]  

        prediction = model.predict(df_input)[0]

        return render_template('dashboard.html', prediction=round(prediction, 2))
    except Exception as e:
        return str(e)
@app.route('/predict_csv', methods=['POST'])
def predict_csv():
    try:
        file = request.files['csv_file']
        if not file:
            return "No file uploaded."
        
        df = pd.read_csv(file)

     
        for col in ['Temperature_Celsius', 'Days_to_Harvest', 'Rainfall_mm']:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mean())

    
        mode_list = ["Fertilizer_Used", "Irrigation_Used", "Weather_Condition"]
        for col in mode_list:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mode()[0])

      
        df_encoded = pd.get_dummies(df, columns=['Crop','Fertilizer_Used','Irrigation_Used','Weather_Condition',"Region", "Soil_Type"], drop_first=True)

        model_features = model.get_booster().feature_names
        for feature in model_features:
            if feature not in df_encoded.columns:
                df_encoded[feature] = 0

        df_encoded = df_encoded[model_features] 

        predictions = model.predict(df_encoded)
        rounded_preds = [round(p, 2) for p in predictions]

        return render_template('dashboard.html', csv_predictions=rounded_preds)

    except Exception as e:
        return str(e)

if __name__ == '__main__':
    app.run(debug=True)
