"""Local Uvicorn server entrypoint for the Nova Retail IT Support Co-Pilot."""

from __future__ import annotations

import uvicorn

from app.core.config import get_settings


def main() -> None:
    """Start the FastAPI server using centralized runtime settings."""
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=(settings.APP_ENV == "development"),
    )


if __name__ == "__main__":
    main()
