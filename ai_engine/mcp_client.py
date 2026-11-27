"""
Real MCP Protocol Client using the official `mcp` Python SDK (`ClientSession`).
Connects via `stdio_client` (spawning `mcp_server/server.py`) or `streamable_http`
when `MCP_SERVER_URL` is set, and logs every tool execution to the database.
"""

import asyncio
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from backend.core.logging_config import logger, request_id_ctx
from backend.database.models import ToolExecutionLog
from backend.database.session import db_session_scope

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class OpsMCPClient:
    """Discovers and invokes MCP tools over the actual MCP protocol."""

    def __init__(self, server_url: Optional[str] = None) -> None:
        self.server_url = (server_url or os.getenv("MCP_SERVER_URL", "")).strip()

    def _log_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        status: str,
        latency_ms: float,
        session_id: Optional[str] = None,
        agent_name: str = "mcp_client",
        error_message: Optional[str] = None,
    ) -> None:
        try:
            with db_session_scope() as db:
                db.add(
                    ToolExecutionLog(
                        request_id=request_id_ctx.get("-"),
                        session_id=session_id,
                        agent_name=agent_name,
                        tool_name=tool_name,
                        arguments_json=json.dumps(arguments, default=str),
                        status=status,
                        latency_ms=latency_ms,
                        error_message=error_message,
                    )
                )
        except Exception as exc:
            logger.debug(f"Could not persist tool execution log: {exc}")

    async def _run_stdio(self, action: str, tool_name: str = "", arguments: Optional[Dict[str, Any]] = None) -> Any:
        env = dict(os.environ)
        env["MCP_TRANSPORT"] = "stdio"
        env["PYTHONPATH"] = ROOT_DIR
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server.server"],
            env=env,
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                if action == "list_tools":
                    res = await session.list_tools()
                    return [{"name": t.name, "description": t.description} for t in res.tools]
                if action == "list_resources":
                    res = await session.list_resources()
                    return [{"uri": str(r.uri), "name": r.name, "description": r.description} for r in res.resources]
                if action == "call_tool":
                    res = await session.call_tool(tool_name, arguments=arguments or {})
                    return self._parse_tool_result(res)
        return None

    async def _run_http(self, action: str, tool_name: str = "", arguments: Optional[Dict[str, Any]] = None) -> Any:
        try:
            from mcp.client.streamable_http import streamable_http_client as _http_client
        except ImportError:
            from mcp.client.streamable_http import streamablehttp_client as _http_client

        async with _http_client(self.server_url) as streams:
            read_stream, write_stream = streams[0], streams[1]
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                if action == "list_tools":
                    res = await session.list_tools()
                    return [{"name": t.name, "description": t.description} for t in res.tools]
                if action == "call_tool":
                    res = await session.call_tool(tool_name, arguments=arguments or {})
                    return self._parse_tool_result(res)
        return None

    @staticmethod
    def _parse_tool_result(result: Any) -> Dict[str, Any]:
        texts = []
        for item in getattr(result, "content", []) or []:
            txt = getattr(item, "text", None)
            if txt is not None:
                texts.append(txt)
        joined = "\n".join(texts).strip()
        if not joined:
            return {"raw": str(result)}
        try:
            parsed = json.loads(joined)
            return parsed if isinstance(parsed, dict) else {"result": parsed}
        except json.JSONDecodeError:
            return {"text": joined}

    async def list_tools_async(self) -> List[Dict[str, Any]]:
        if self.server_url:
            return await self._run_http("list_tools")
        return await self._run_stdio("list_tools")

    async def call_tool_async(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        agent_name: str = "mcp_client",
    ) -> Dict[str, Any]:
        args = arguments or {}
        start = time.perf_counter()
        try:
            if self.server_url:
                output = await self._run_http("call_tool", tool_name, args)
            else:
                output = await self._run_stdio("call_tool", tool_name, args)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            status = "error" if isinstance(output, dict) and output.get("error") else "success"
            self._log_tool_call(
                tool_name=tool_name,
                arguments=args,
                status=status,
                latency_ms=latency_ms,
                session_id=session_id,
                agent_name=agent_name,
                error_message=output.get("error") if isinstance(output, dict) else None,
            )
            return output
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            self._log_tool_call(
                tool_name=tool_name,
                arguments=args,
                status="error",
                latency_ms=latency_ms,
                session_id=session_id,
                agent_name=agent_name,
                error_message=str(exc),
            )
            return {"error": f"MCP tool '{tool_name}' failed: {exc}", "status": "error"}

    def call_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        agent_name: str = "mcp_client",
    ) -> Dict[str, Any]:
        """Synchronous helper safe to call inside or outside an active asyncio loop."""
        try:
            asyncio.get_running_loop()
            # Run inside a dedicated thread when already inside an event loop (e.g. FastAPI async route)
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    asyncio.run,
                    self.call_tool_async(tool_name, arguments, session_id=session_id, agent_name=agent_name),
                ).result()
        except RuntimeError:
            return asyncio.run(
                self.call_tool_async(tool_name, arguments, session_id=session_id, agent_name=agent_name)
            )
