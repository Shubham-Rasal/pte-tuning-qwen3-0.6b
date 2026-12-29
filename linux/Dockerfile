# Linux (4-KiB page) environment for the OS-level MMU proof. Used via Docker Desktop on Apple Silicon:
# the linuxkit arm64 kernel runs with 4096-byte pages (check: `getconf PAGE_SIZE`).
FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev libgomp1 coreutils procps \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir transformers==5.27.1 safetensors numpy
WORKDIR /work
CMD ["bash"]
