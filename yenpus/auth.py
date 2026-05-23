"""API key authentication and JWT token management."""

import asyncio
import time
from typing import Optional

from yenpus.config import Config
from yenpus.exceptions import AuthError


class AuthManager:
    """Manages API key authentication and JWT token lifecycle."""

    def __init__(self, config: Config):
        self.config = config
        self.jwt_token: Optional[str] = None
        self.token_expiry: Optional[float] = None
        self._lock = asyncio.Lock()

    async def verify_api_key(self) -> str:
        """Verify API key and obtain JWT token.

        Returns:
            str: JWT token valid for 24 hours.

        Raises:
            AuthError: If API key is invalid.
        """
        # In production, this would POST to /api/v1/auth/verify
        # For now, return a mock token
        if not self.config.api_key.startswith("yen_"):
            raise AuthError("Invalid API key format")

        # Generate mock JWT (in production, from Hub)
        self.jwt_token = f"jwt_{self.config.api_key[-10:]}_mock"
        self.token_expiry = time.time() + 86400  # 24 hours
        return self.jwt_token

    async def get_valid_token(self) -> str:
        """Get a valid JWT token, refreshing if necessary.

        Returns:
            str: Valid JWT token.
        """
        async with self._lock:
            # Check if token exists and is not expiring soon (refresh 5 min before expiry)
            if (
                self.jwt_token
                and self.token_expiry
                and time.time() < self.token_expiry - 300
            ):
                return self.jwt_token

            # Token missing or expired, verify API key
            return await self.verify_api_key()

    def get_auth_header(self) -> dict:
        """Get Authorization header dict.

        Returns:
            dict: Header dict with 'Authorization' key.

        Raises:
            AuthError: If no valid token is available.
        """
        if not self.jwt_token:
            raise AuthError("Not authenticated. Call get_valid_token() first.")
        return {"Authorization": f"Bearer {self.jwt_token}"}
