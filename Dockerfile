FROM python:3.9-slim

WORKDIR /opt/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy necessary files
COPY core/models/final_classifier.pkl /opt/app/core/models/final_classifier.pkl
COPY app/ /opt/app/app/

ENV MODEL_PATH=/opt/app/core/models/final_classifier.pkl
ENV PYTHONPATH=/opt/app

EXPOSE 8000

# Use waitress for production WSGI server on Windows/Linux instead of uvicorn/fastapi
CMD ["waitress-serve", "--host=0.0.0.0", "--port=8000", "app.server:app"]
