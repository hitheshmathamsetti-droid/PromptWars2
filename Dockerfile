FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY start.sh ./start.sh

RUN sed -i 's/\r$//' ./start.sh && chmod +x ./start.sh

EXPOSE 8080

CMD ["./start.sh"]

