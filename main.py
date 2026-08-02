from fastapi import FastAPI
from pydantic import BaseModel
import joblib


app = FastAPI()

model = joblib.load('avocado_model.pkl')
scaler = joblib.load('scaler.pkl')
color_encoder = joblib.load("color_encoder.pkl")
ripeness_encoder = joblib.load("ripeness_encoder.pkl")

class AvocadoData(BaseModel):
    firmness: float
    hue: float
    saturation: float
    brightness: float
    color_category: str
    sound_db: float
    weight_g: float
    size_cm3: float




@app.get('/')
def home():
    return {'message': 'Avocado Ripeness API работает'}



@app.post("/predict")
def predict(data: AvocadoData):

    color = color_encoder.transform([data.color_category])[0]

    input_data = [[
        data.firmness,
        data.hue,
        data.saturation,
        data.brightness,
        color,
        data.sound_db,
        data.weight_g,
        data.size_cm3
    ]]

    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)

    result = ripeness_encoder.inverse_transform(prediction)[0]

    return {
        "predicted_ripeness": result
    }

if __name__ == "__main__":
    print('Программа запустилось')

    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)












