FROM python:3.11-slim

WORKDIR /app

# System deps for scikit-learn/matplotlib at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 libatlas3-base && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Secrets come ONLY from environment variables (set at deploy time, never in
# the image). Sanity-check that the process refuses to start without a key.
ENV PYTHONUNBUFFERED=1
ENV DEMO_MODE=0

EXPOSE 8501

CMD ["streamlit", "run", "ui/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true"]