"""YenPUs configuration management."""

import os
from dataclasses import dataclass, field

from yenpus.exceptions import ConfigError


@dataclass
class Config:
    """Global configuration for YenPUs SDK."""

    api_key: str = field(default="")
    hub_url: str = field(default="https://hub.yenpus.dev")
    ws_url: str = field(default="wss://hub.yenpus.dev/ws/sdk")
    request_timeout: int = field(default=30)
    max_retries: int = field(default=3)
    retry_backoff_factor: float = field(default=2.0)

    def __post_init__(self):
        if not self.api_key:
            raise ConfigError(
                "API key is required. Set via Config.api_key or YENPUS_API_KEY env var."
            )
        if not self.api_key.startswith("yen_"):
            raise ConfigError("Invalid API key format. Must start with 'yen_'")

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        api_key = os.getenv("YENPUS_API_KEY", "")
        hub_url = os.getenv("YENPUS_HUB_URL", "https://hub.yenpus.dev")
        ws_url = os.getenv("YENPUS_WS_URL", "wss://hub.yenpus.dev/ws/sdk")
        request_timeout = int(os.getenv("YENPUS_REQUEST_TIMEOUT", "30"))
        max_retries = int(os.getenv("YENPUS_MAX_RETRIES", "3"))
        retry_backoff_factor = float(os.getenv("YENPUS_RETRY_BACKOFF", "2.0"))

        return cls(
            api_key=api_key,
            hub_url=hub_url,
            ws_url=ws_url,
            request_timeout=request_timeout,
            max_retries=max_retries,
            retry_backoff_factor=retry_backoff_factor,
        )


# Global config instance (set via yenpus.init)
_global_config: Config = None


def get_config() -> Config:
    """Get global config. Raises error if not initialized."""
    if _global_config is None:
        raise ConfigError(
            "YenPUs not initialized. Call yenpus.init(api_key='...') first."
        )
    return _global_config


def set_config(config: Config) -> None:
    """Set global config."""
    global _global_config
    _global_config = config
