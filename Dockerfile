FROM python:3.10-slim

# Install system dependencies including all OpenGL/X11 support libraries
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy project files
COPY . .

# Create required directories
RUN mkdir -p templates static

# Move HTML files to templates folder if in root
RUN if [ -f index.html ]; then mv index.html templates/index.html; fi && \
    if [ -f info.html ]; then mv info.html templates/info.html; fi

# Set environment variables FIRST
ENV LIBGL_ALWAYS_INDIRECT=1
ENV DISPLAY=:99

# Install opencv-python-headless FIRST, then uninstall any regular opencv
RUN pip install --no-cache-dir opencv-python-headless==4.9.0.80 && \
    pip uninstall -y opencv-python 2>/dev/null || true

# Install all other dependencies explicitly
RUN pip install --no-cache-dir \
    fastapi==0.115.0 \
    uvicorn==0.30.6 \
    python-multipart==0.0.9 \
    torch==2.1.2 \
    torchvision==0.16.2 \
    timm==1.0.3 \
    albumentations==1.4.3 \
    grad-cam==1.5.0 \
    numpy==1.26.4 \
    Pillow==10.3.0

# Verify opencv-python-headless is installed
RUN python -c "import cv2; print(f'OpenCV version: {cv2.__version__}')"

# Expose port
EXPOSE 7860

# Start app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]