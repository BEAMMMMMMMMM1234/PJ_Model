FROM paddlepaddle/paddle:3.3.0

# ตั้งค่า Environment Variables เพื่อข้ามการเช็คเน็ตและลด Log ที่ไม่จำเป็น
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
ENV PYTHONUNBUFFERED=1
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV FLAGS_allocator_strategy=auto_growth
ENV HOME=/app/output/.cache/paddlex-home
ENV YOLO_CONFIG_DIR=/app/output/.cache/ultralytics
ENV MPLCONFIGDIR=/app/output/.cache/matplotlib

# ติดตั้ง dependencies ของระบบ
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    gcc \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# สร้างโฟลเดอร์ runtime ไว้ล่วงหน้าเพื่อลดปัญหา permission ตอนเริ่มรัน
RUN mkdir -p /app/output/.cache /app/output/yolo_crops /app/uploads

# อัปเกรด pip และติดตั้ง library
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# ก๊อปปี้ไฟล์ทั้งหมดเข้าคอนเทนเนอร์
COPY . .

# รันสคริปต์หลักแบบ CLI
CMD ["python", "-u", "main.py"]
