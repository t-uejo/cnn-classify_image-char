FROM python:3.10-slim

RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir \
                Pillow==9.5.0 \
                tensorflow==2.12.1 \
                keras==2.12.0

RUN mkdir -p /mnt/local
WORKDIR /mnt/local
