"""
Stock Analysis Dashboard – FastAPI backend
"""
import io
import json
from typing import Optional

import pandas as pd
from fastapi import FastAPI, Request, Form, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from analyzer import analyze_multiple

app = FastAPI(title="Stock Analysis Dashboard")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/analyze")
async def analyze(
    tickers: str = Form(...),
    csv_file: Optional[UploadFile] = File(None),
):
    raw_tickers = [t.strip().upper() for t in tickers.split(",") if t.strip()]
    if not raw_tickers:
        raise HTTPException(status_code=400, detail="No tickers provided")
    if len(raw_tickers) > 8:
        raise HTTPException(status_code=400, detail="Maximum 8 tickers at once")

    csv_df = None
    if csv_file and csv_file.filename:
        try:
            content = await csv_file.read()
            csv_df = pd.read_csv(io.StringIO(content.decode("utf-8")), index_col=0, parse_dates=True)
            # Normalise column names
            csv_df.columns = [c.strip().title() for c in csv_df.columns]
            required = {"Open", "High", "Low", "Close"}
            if not required.issubset(set(csv_df.columns)):
                csv_df = None  # ignore malformed CSV silently
        except Exception:
            csv_df = None

    results = analyze_multiple(raw_tickers, csv_df if len(raw_tickers) == 1 else None)
    return JSONResponse(content=results)


@app.get("/health")
async def health():
    return {"status": "ok"}
