"""
Dedicated Uber Ops AI MCP Server built with the official Python MCP SDK (mcp 2.x MCPServer).
Supports stdio (default for local agent subprocesses) and streamable-http/sse for Docker deployment.
"""

import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    from mcp.server.mcpserver import MCPServer
    _IS_MCP_V2 = True
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer
    _IS_MCP_V2 = False

from mcp_server.tools.ops_tools import register_tools
from mcp_server.resources.ops_resources import register_resources_and_prompts

MCP_HOST = os.getenv("MCP_HOST", "0.0.0.0")
MCP_PORT = int(os.getenv("MCP_PORT", "8090"))
MCP_TRANSPORT = os.getenv("MCP_TRANSPORT", "stdio")

if _IS_MCP_V2:
    mcp = MCPServer(
        name="UberOpsMCP",
        description="NYC Ride-Hailing Operations MCP Server exposing demand, traffic, weather, fleet, revenue, and RAG tools.",
    )
else:
    mcp = MCPServer(name="UberOpsMCP", host=MCP_HOST, port=MCP_PORT)

register_tools(mcp)
register_resources_and_prompts(mcp)


def main() -> None:
    if _IS_MCP_V2 and MCP_TRANSPORT in ("streamable-http", "sse"):
        mcp.run(transport=MCP_TRANSPORT, host=MCP_HOST, port=MCP_PORT)
    else:
        mcp.run(transport=MCP_TRANSPORT)


if __name__ == "__main__":
    main()
