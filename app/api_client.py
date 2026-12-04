"""
app/api_client.py — the only way agents talk to the Travel API.

Adds the API key, a timeout and friendly errors in one place, so a stopped
API produces "start the API" instead of a stack trace inside an agent.
"""
from typing import Any, Optional

import requests

from app import config
from app.session_context import mark_turn_error


class ApiError(RuntimeError):
    """Raised for any failed call; the message is safe to show the user."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


_session = requests.Session()


def _request(method: str, path: str, **kwargs: Any) -> Any:
    url = f"{config.API_BASE}{path}"
    headers = {"X-API-Key": config.require_api_key()}
    try:
        response = _session.request(method, url, headers=headers,
                                    timeout=config.API_TIMEOUT_SECONDS, **kwargs)
    except requests.RequestException:
        mark_turn_error()
        raise ApiError(f"The travel API isn't reachable at {config.API_BASE}. "
                       "Start it with: uvicorn app.main:app")
    if response.status_code == 401:
        mark_turn_error()
        raise ApiError("The travel API rejected the API key (check API_KEY in .env).", 401)
    if response.status_code >= 400:
        if response.status_code >= 500:
            mark_turn_error()
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(f"Travel API error {response.status_code}: {detail}", response.status_code)
    return response.json()


def api_get(path: str, params: Optional[dict] = None) -> Any:
    return _request("GET", path, params=params)


def api_post(path: str, payload: dict) -> Any:
    return _request("POST", path, json=payload)


def api_is_up() -> bool:
    try:
        return _session.get(f"{config.API_BASE}/", timeout=3).ok
    except requests.RequestException:
        return False
