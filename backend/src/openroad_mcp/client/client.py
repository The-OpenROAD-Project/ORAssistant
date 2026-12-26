import os
import asyncio
import nest_asyncio
import logging
from typing import Any
from datetime import timedelta
from langchain_mcp_adapters.client import MultiServerMCPClient  # type: ignore

MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:3001/mcp/")

_tools_cache: Any = None


async def get_tools_async() -> Any:
    """Get MCP tools asynchronously"""
    global _tools_cache
    if _tools_cache is None:
        try:
            client = MultiServerMCPClient(
                {
                    "orfs_cmd": {
                        "transport": "streamable_http",
                        "url": MCP_SERVER_URL,
                        # 2h HTTP/SSE timeout for long synchronous ORFS make runs.
                        "timeout": timedelta(hours=2),
                        "sse_read_timeout": timedelta(hours=2),
                    },
                }
            )
            _tools_cache = await client.get_tools()
            logging.info("Successfully connected to MCP server and retrieved tools")
        except Exception as e:
            # Leave the cache unset so the next request tries to connect again.
            logging.warning(f"Failed to connect to MCP server: {e}")
            return []
    return _tools_cache


def get_tools() -> Any:
    """Get MCP tools synchronously"""
    try:
        try:
            _loop = asyncio.get_running_loop()
            nest_asyncio.apply()
            return asyncio.run(get_tools_async())
        except RuntimeError:
            return asyncio.run(get_tools_async())
    except Exception as e:
        logging.warning(f"Failed to connect to MCP server: {e}")
        return []
