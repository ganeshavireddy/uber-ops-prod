FROM python:3.12-slim
WORKDIR /app
COPY frontend/requirements.txt ./frontend/requirements.txt
RUN pip install --no-cache-dir -r frontend/requirements.txt
COPY frontend ./frontend
COPY backend/services/zones.py ./backend/services/zones.py
RUN touch ./backend/__init__.py ./backend/services/__init__.py
ENV PYTHONPATH=/app
EXPOSE 8501
CMD ["sh", "-c", "streamlit run frontend/streamlit_app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
