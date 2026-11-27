FROM python:3.12-slim
WORKDIR /app
COPY mcp_server/requirements.txt ./mcp_server/requirements.txt
RUN pip install --no-cache-dir -r mcp_server/requirements.txt
COPY mcp_server ./mcp_server
COPY backend/services/zones.py ./backend/services/zones.py
RUN touch ./backend/__init__.py ./backend/services/__init__.py
ENV MCP_TRANSPORT=streamable-http
ENV MCP_HOST=0.0.0.0
ENV MCP_PORT=8090
EXPOSE 8090
CMD ["python", "-m", "mcp_server.server"]
