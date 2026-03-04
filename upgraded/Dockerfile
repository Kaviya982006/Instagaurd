FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create directory for plots
RUN mkdir -p static/plots

# Run training on first boot if model doesn't exist
RUN python train_model.py

# Expose port
EXPOSE 8000

# Production server — 4 workers
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:8000", "--timeout", "120", "app:app"]
