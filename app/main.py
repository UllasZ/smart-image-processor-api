from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.images import router
from app.config import settings

import uvicorn

app = FastAPI(
    title="Smart Image Processor",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ALLOW_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Smart Image Platform API is running. Visit /docs"}

# Register endpoints
app.include_router(router, prefix="/api")

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=settings.api.host,
        port=settings.api.port,
        log_level=settings.log.log_level.lower(),
        reload=settings.log.debug,
    )
