FROM python:3.9-slim
WORKDIR /app

# 1. COPY requirements FIRST
COPY requirements.txt .

# 2. THEN install them
RUN pip install --no-cache-dir -r requirements.txt

# 3. Finally copy the rest of the code
COPY . .

CMD ["python", "worker.py"]