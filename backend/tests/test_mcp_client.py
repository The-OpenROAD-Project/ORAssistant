from unittest.mock import AsyncMock, patch

import pytest

from src.openroad_mcp.client import client


@pytest.fixture(autouse=True)
def empty_tools_cache(monkeypatch):
    monkeypatch.setattr(client, "_tools_cache", None)


def test_get_tools_retries_after_failed_connection():
    """A server that starts after the first request must become usable."""
    with patch.object(client, "MultiServerMCPClient") as mock_client:
        mock_client.return_value.get_tools = AsyncMock(
            side_effect=[ConnectionError("server not started"), ["make_step"]]
        )

        assert client.get_tools() == []
        assert client.get_tools() == ["make_step"]


def test_get_tools_caches_successful_connection():
    with patch.object(client, "MultiServerMCPClient") as mock_client:
        get_tools = AsyncMock(return_value=["make_step"])
        mock_client.return_value.get_tools = get_tools

        assert client.get_tools() == ["make_step"]
        assert client.get_tools() == ["make_step"]
        get_tools.assert_awaited_once()
