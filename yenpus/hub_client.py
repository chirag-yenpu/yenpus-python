"""HTTP and WebSocket client for Hub communication."""

import asyncio
import json
from typing import Any, Dict, Optional

import httpx

from yenpus.auth import AuthManager
from yenpus.config import Config
from yenpus.exceptions import HubConnectionError


class HubClient:
    """Async HTTP client for Hub API."""

    def __init__(self, config: Config, auth_manager: AuthManager):
        self.config = config
        self.auth_manager = auth_manager
        self.client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self):
        self.client = httpx.AsyncClient(
            base_url=self.config.hub_url,
            timeout=self.config.request_timeout,
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.client:
            await self.client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        **kwargs,
    ) -> Dict[str, Any]:
        """Make HTTP request with auth and retry logic.

        Args:
            method: HTTP method (GET, POST, etc.)
            path: API endpoint path
            **kwargs: Additional arguments to pass to httpx

        Returns:
            Response JSON dict

        Raises:
            HubConnectionError: On request failure or non-2xx response
        """
        if not self.client:
            raise HubConnectionError("Client not initialized. Use 'async with' context.")

        # Get valid JWT token
        token = await self.auth_manager.get_valid_token()
        headers = {"Authorization": f"Bearer {token}"}
        headers.update(kwargs.get("headers", {}))

        last_error = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                response = await self.client.request(
                    method,
                    path,
                    headers=headers,
                    **{k: v for k, v in kwargs.items() if k != "headers"},
                )
                response.raise_for_status()
                return response.json() if response.text else {}
            except httpx.HTTPError as e:
                last_error = e
                if attempt < self.config.max_retries:
                    wait_time = self.config.retry_backoff_factor ** (attempt - 1)
                    await asyncio.sleep(wait_time)

        raise HubConnectionError(f"Request failed after {self.config.max_retries} retries: {last_error}")

    async def get(self, path: str, **kwargs) -> Dict[str, Any]:
        """Make GET request."""
        return await self._request("GET", path, **kwargs)

    async def post(self, path: str, json: Dict = None, **kwargs) -> Dict[str, Any]:
        """Make POST request."""
        return await self._request("POST", path, json=json, **kwargs)

    async def post_multipart(self, path: str, files: Dict, **kwargs) -> Dict[str, Any]:
        """Make multipart POST request."""
        return await self._request("POST", path, files=files, **kwargs)


class HubWebSocket:
    """WebSocket client for Hub real-time communication."""

    def __init__(self, config: Config, auth_manager: AuthManager):
        self.config = config
        self.auth_manager = auth_manager
        self.ws = None
        self._pending_futures: Dict[str, asyncio.Future] = {}
        self._listener_task: Optional[asyncio.Task] = None

    async def connect(self) -> None:
        """Connect to Hub WebSocket."""
        try:
            token = await self.auth_manager.get_valid_token()
            # In production, WebSocket would connect with auth
            # For now, just set connected flag
            self.ws = True  # Mock connected state
        except Exception as e:
            raise HubConnectionError(f"Failed to connect WebSocket: {e}")

    async def disconnect(self) -> None:
        """Disconnect from WebSocket."""
        if self.ws:
            # Clean up pending futures
            for future in self._pending_futures.values():
                if not future.done():
                    future.cancel()
            self._pending_futures.clear()
            self.ws = None

    async def send_request(self, request_id: str, payload: Dict) -> Dict[str, Any]:
        """Send request and wait for response."""
        if not self.ws:
            raise HubConnectionError("WebSocket not connected")

        future: asyncio.Future = asyncio.Future()
        self._pending_futures[request_id] = future

        # In production, send payload with request_id
        # For now, return mock response
        await asyncio.sleep(0.1)  # Simulate network delay
        response = {"request_id": request_id, "status": "ok"}
        future.set_result(response)

        return await future
