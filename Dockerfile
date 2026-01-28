FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Create directories
RUN mkdir -p /app/characters /app/temp /app/output

# Expose port
EXPOSE 5000

# Environment variables (override these when running)
ENV GEMINI_API_KEY=""
ENV KLING_API_KEY=""
ENV KLING_API_SECRET=""

# Run the web UI
CMD ["python", "web_ui.py"]
