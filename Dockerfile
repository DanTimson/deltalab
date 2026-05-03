FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY notebooks/ notebooks/

# src/ importable without package prefix
ENV PYTHONPATH=/app/src

ENTRYPOINT ["python", "src/pipeline.py"]
CMD ["--help"]