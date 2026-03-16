FROM python:3.11-slim

WORKDIR /app

COPY app.py .
COPY index.html .

EXPOSE 7860

CMD ["python", "app.py"]
