"""YenPUs Local Hub Server — FastAPI application entry point.

Run with:
    uvicorn hub_server.main:app --host 127.0.0.1 --port 8000

Or in Python:
    from hub_server.main import create_app
    app = create_app()
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from hub_server.aggregator import GradientAggregator
from hub_server.gate1_routes import router as gate1_router
from hub_server.payload_routes import router as payload_router
from hub_server.routes import get_aggregator, router

# ------------------------------------------------------------------ #
# Singleton aggregator                                                  #
# ------------------------------------------------------------------ #

_aggregator: GradientAggregator = GradientAggregator()


def _get_aggregator() -> GradientAggregator:
    """FastAPI dependency that returns the singleton aggregator."""
    return _aggregator


# ------------------------------------------------------------------ #
# App factory                                                           #
# ------------------------------------------------------------------ #

def create_app() -> FastAPI:
    """Create and configure the FastAPI Hub application.

    Returns a fresh app instance — useful for testing (each test can
    call ``create_app()`` and override ``dependency_overrides``).
    """
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Reset aggregator on startup (fresh state per app instance)
        app.state.aggregator = GradientAggregator()
        app.dependency_overrides[get_aggregator] = lambda: app.state.aggregator
        yield
        # Cleanup on shutdown
        app.state.aggregator = None

    application = FastAPI(
        title="YenPUs Local Hub",
        version="0.2.0",
        description=(
            "Local gradient aggregation server for single-model training + "
            "Gate 1 payload/result endpoints for APK validation."
        ),
        lifespan=lifespan,
    )
    # Allow the APK (and browsers, and curl from anywhere) to hit the Hub.
    # For POC only — production would restrict origins.
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(router)
    application.include_router(payload_router)
    application.include_router(gate1_router)
    return application


# ------------------------------------------------------------------ #
# Default app instance (for uvicorn)                                    #
# ------------------------------------------------------------------ #

app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "hub_server.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="info",
    )
