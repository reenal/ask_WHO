# Use official Python slim image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy only requirements first for caching
COPY backend/requirements.txt ./

# Upgrade pip and install dependencies
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy the entire project (adjust paths if needed)
COPY . /app

# Set PYTHONPATH so src imports work
ENV PYTHONPATH=/app

# Expose FastAPI port
EXPOSE 8000

# Run Uvicorn server
CMD ["uvicorn", "backend.app_main:app", "--host", "0.0.0.0", "--port", "8000"]
