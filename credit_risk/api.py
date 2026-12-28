"""HTTP service and demo page. Run with: uvicorn credit_risk.api:app"""

from functools import cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from credit_risk.scoring import Assessment, LoanApplication, assess, load_model

PAGE = Path(__file__).with_name("page.html")

app = FastAPI(title="Loan default risk", version="1.0.0")
trained_model = cache(load_model)


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(PAGE)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/assess")
def assess_application(application: LoanApplication) -> Assessment:
    try:
        model = trained_model()
    except FileNotFoundError as missing:
        raise HTTPException(503, "The model is not trained yet.") from missing
    return assess(application, model)
