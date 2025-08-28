from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
import pandas as pd
import io
import numpy as np
import os

# Import your EDA and ML functions
from eda import clean_data, generate_plots, get_descriptive_stats, prepare_for_corr_generic
from ml import simple_regression, simple_classification

# Optional: folder to save cleaned CSVs
CLEANED_FOLDER = "cleaned_files"
os.makedirs(CLEANED_FOLDER, exist_ok=True)

app = FastAPI()

# -----------------------------
# Endpoint 1: Upload CSV & Run EDA + ML
# -----------------------------
@app.post("/upload_csv/")
async def upload_csv(file: UploadFile = File(...), target_col: str = None):
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file. Error: {str(e)}")

    # 1️⃣ Clean data
    df_cleaned = clean_data(df)

    # 2️⃣ Descriptive stats
    desc_stats = get_descriptive_stats(df_cleaned)

    # 3️⃣ Generate plots
    plots = generate_plots(df_cleaned)

    # 4️⃣ Simple ML if target_col is provided
    ml_results = None
    if target_col and target_col in df_cleaned.columns:
        if np.issubdtype(df_cleaned[target_col].dtype, np.number):
            ml_results = simple_regression(df_cleaned, target_col)
        else:
            ml_results = simple_classification(df_cleaned, target_col)

    # 5️⃣ Save cleaned CSV on server
    cleaned_filename = os.path.join(CLEANED_FOLDER, f"cleaned_{file.filename}")
    df_cleaned.to_csv(cleaned_filename, index=False)

    # 6️⃣ Prepare response
    response = {
        "num_rows": df_cleaned.shape[0],
        "num_cols": df_cleaned.shape[1],
        "columns": list(df_cleaned.columns),
        "column_types": {col: str(dtype) for col, dtype in df_cleaned.dtypes.items()},
        "descriptive_stats": desc_stats,
        "plots_base64": plots,
        "ml_results": ml_results,
        "cleaned_csv_filename": f"cleaned_{file.filename}"
    }

    return jsonable_encoder(response)


# -----------------------------
# Endpoint 2: Download Cleaned CSV (structure-preserving)
# -----------------------------
@app.post("/download_cleaned_csv/")
async def download_cleaned_csv(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file. Error: {str(e)}")

    # 1️⃣ Clean the data (fill missing values only)
    df_cleaned = clean_data(df)

    # 2️⃣ Convert to CSV bytes
    csv_bytes = df_cleaned.to_csv(index=False).encode('utf-8')

    # 3️⃣ Return as downloadable file
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=cleaned_dataset.csv"}
    )


# -----------------------------
# Endpoint 3: Download Analysis-Ready CSV (with dummies/drop text)
# -----------------------------
@app.post("/download_analysis_ready_csv/")
async def download_analysis_ready_csv(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file. Error: {str(e)}")

    # 1️⃣ Clean & encode categorical for ML
    df_ready = prepare_for_corr_generic(df)

    # 2️⃣ Convert to CSV bytes
    csv_bytes = df_ready.to_csv(index=False).encode('utf-8')

    # 3️⃣ Return as downloadable file
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=analysis_ready_dataset.csv"}
    )
