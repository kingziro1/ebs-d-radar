FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.yaml README.md ./
COPY src/ ./src/
COPY web/ ./web/
COPY docs/ ./docs/
COPY reports/ ./reports/

ENV PYTHONPATH=/app/src
ENV PORT=7860

EXPOSE 7860

# Works seamlessly on Hugging Face Spaces (port 7860) and Render ($PORT)
CMD ["sh", "-c", "python3 -m ebs_radar.cli serve --host 0.0.0.0 --port ${PORT:-7860}"]
