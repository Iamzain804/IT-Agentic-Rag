"""FastAPI routes, background task dispatchers, and HTTP schemas."""

from app.api.routes import router as api_router

__all__ = ["api_router"]
