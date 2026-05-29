"""YenPUs Python SDK — Distributed mobile training."""

from yenpus._version import __version__
from yenpus.adapter import Adapter
from yenpus.auth import AuthManager
from yenpus.config import Config, set_config
from yenpus.exceptions import (
    AuthError,
    CompilationError,
    ConfigError,
    HubConnectionError,
    JobError,
    PrivacyError,
    TimeoutError,
    YenPUsError,
)
from yenpus.hub_client import HubClient, HubWebSocket
from yenpus.job import Job

__all__ = [
    "__version__",
    "init",
    "Job",
    "Adapter",
    "Config",
    "AuthManager",
    "HubClient",
    "HubWebSocket",
    "YenPUsError",
    "AuthError",
    "JobError",
    "PrivacyError",
    "CompilationError",
    "TimeoutError",
    "HubConnectionError",
    "ConfigError",
    "set_config",
    "get_auth_manager",
    "get_hub_client",
    "get_hub_ws",
]

# Global SDK state
_auth_manager = None
_hub_client = None
_hub_ws = None


async def init(api_key: str, hub_url: str = None) -> None:
    """Initialize YenPUs SDK.

    Args:
        api_key: API key (starts with 'yen_')
        hub_url: Hub URL (optional, defaults to https://hub.yenpus.dev)

    Raises:
        ConfigError: If API key is invalid
    """
    global _auth_manager, _hub_client, _hub_ws

    config = Config(
        api_key=api_key,
        hub_url=hub_url or "https://hub.yenpus.dev",
    )
    set_config(config)

    _auth_manager = AuthManager(config)
    _hub_client = HubClient(config, _auth_manager)
    _hub_ws = HubWebSocket(config, _auth_manager)

    # Verify API key
    await _auth_manager.verify_api_key()


def get_auth_manager() -> AuthManager:
    """Get global auth manager."""
    if _auth_manager is None:
        raise ConfigError("SDK not initialized. Call yenpus.init() first.")
    return _auth_manager


def get_hub_client() -> HubClient:
    """Get global Hub HTTP client."""
    if _hub_client is None:
        raise ConfigError("SDK not initialized. Call yenpus.init() first.")
    return _hub_client


def get_hub_ws() -> HubWebSocket:
    """Get global Hub WebSocket client."""
    if _hub_ws is None:
        raise ConfigError("SDK not initialized. Call yenpus.init() first.")
    return _hub_ws
