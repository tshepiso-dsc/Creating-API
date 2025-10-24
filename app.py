from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import pandas as pd
import joblib
import io
import uvicorn

app = FastAPI(title="ML Model Prediction API",
              description="An API to serve predictions from a pre-trained ML model.",
              version="1.0")
model = joblib.load("random_forest_model.joblib")

REQUIRED_COLUMNS = ['transaction_id', 'timestamp', 'sender_account', 'receiver_account',
       'amount', 'transaction_type', 'merchant_category', 'location',
       'device_used', 'time_since_last_transaction',
       'payment_channel', 'ip_address', 'device_hash', 'hour', 'day', 'month',
       'year', 'weekday']
@app.get("fraud-check")
def read_root():
    return {"message": "Welcome to the ML Model Prediction API"}
@app.post("/upload-csv/", response_class=JSONResponse)
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        return JSONResponse(status_code=400, content={"error": "Invalid file format. Please upload a CSV file."})
    content = await file.read()
    try:
        df = pd.read_csv(io.StringIO(content.decode('utf-8')))
    except UnicodeDecodeError as e:
        return JSONResponse(status_code=400, content={"message": f"Could not read CSV file: {str(e)}"})
   
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return JSONResponse(status_code=400, content={"error": f"Missing columns: {', '.join(missing_cols)}"})
    
    try:
        df_model = df[REQUIRED_COLUMNS].copy()
    except (KeyError, AttributeError, TypeError) as e:
        return JSONResponse(status_code=400, content={"message": f"Required columns collection failed: {str(e)}"})
  
    try:
        predictions = model.predict(df_model)
    except (ValueError, RuntimeError, KeyError) as e:
        return JSONResponse(status_code=500, content={"message": f"Model prediction failed: {str(e)}"})
    
    df['is_fraud'] = predictions
    results = df[['transaction_id', 'is_fraud']].to_dict(orient='records')
    
    return JSONResponse(status_code=200, content={"predictions": results})

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8055)