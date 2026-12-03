"""
FastAPI application entry point for AMIGO PS8 Backend API.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from apps.api.routes import router as api_router

app = FastAPI(
    title="AMIGO PS8 API",
    description="Assignment Question Iteration & Variation Generation System — AMYPO 2026 PS8",
    version="1.5.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("apps.api.main:app", host="0.0.0.0", port=8000, reload=True)
