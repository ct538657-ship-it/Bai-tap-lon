"""
Transaction Anomaly Detection API
Using FastAPI for REST API endpoints
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
from io import StringIO
import json
from anomaly_detector import AnomalyDetector

app = FastAPI(title="Transaction Anomaly Detector", version="1.0.0")

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = None


@app.on_event("startup")
async def startup_event():
    """Initialize detector on startup"""
    global detector
    detector = AnomalyDetector()


@app.get("/")
async def read_root():
    """API information endpoint"""
    return {
        "name": "Transaction Anomaly Detection API",
        "version": "1.0.0",
        "endpoints": {
            "POST /analyze": "Analyze transactions for anomalies",
            "POST /upload": "Upload CSV file for analysis",
            "GET /health": "Health check"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}


@app.post("/analyze")
async def analyze_transactions(data: dict):
    """
    Analyze transactions for anomalies
    
    Expected input:
    {
        "transactions": [
            {"amount": 100, "date": "2024-01-01", "category": "food"},
            ...
        ]
    }
    """
    try:
        if not data or "transactions" not in data:
            raise HTTPException(status_code=400, detail="Missing 'transactions' field")
        
        df = pd.DataFrame(data["transactions"])
        
        if df.empty:
            raise HTTPException(status_code=400, detail="No transactions provided")
        
        # Ensure 'amount' column exists
        if "amount" not in df.columns:
            raise HTTPException(status_code=400, detail="Missing 'amount' column")
        
        results = detector.detect_anomalies(df)
        
        return {
            "status": "success",
            "total_transactions": len(df),
            "anomalies_detected": int(results["anomaly"].sum()),
            "anomaly_percentage": float((results["anomaly"].sum() / len(df)) * 100),
            "anomalous_transactions": results[results["anomaly"] == 1].to_dict(orient="records"),
            "normal_transactions_count": int((results["anomaly"] == 0).sum())
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload_ledger(file: UploadFile = File(...)):
    """
    Upload CSV file for analysis
    Expected columns: amount, date, category (optional), description (optional)
    """
    try:
        contents = await file.read()
        df = pd.read_csv(StringIO(contents.decode("utf-8")))
        
        if df.empty:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        
        if "amount" not in df.columns:
            raise HTTPException(status_code=400, detail="CSV must contain 'amount' column")
        
        results = detector.detect_anomalies(df)
        
        return {
            "status": "success",
            "filename": file.filename,
            "total_transactions": len(df),
            "anomalies_detected": int(results["anomaly"].sum()),
            "anomaly_percentage": float((results["anomaly"].sum() / len(df)) * 100),
            "anomalous_transactions": results[results["anomaly"] == 1].to_dict(orient="records"),
            "normal_transactions_count": int((results["anomaly"] == 0).sum()),
            "statistics": {
                "mean_amount": float(df["amount"].mean()),
                "std_amount": float(df["amount"].std()),
                "min_amount": float(df["amount"].min()),
                "max_amount": float(df["amount"].max())
            }
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
