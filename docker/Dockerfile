# PyTorch + CUDA runtime image with this repo's scripts.
# Choose a base tag that matches your driver (see https://hub.docker.com/r/pytorch/pytorch/tags).
# Blackwell GPUs (RTX 50xx / B200) need a CUDA 12.8+ image.
ARG BASE_IMAGE=pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKDIR /app
COPY requirements/ requirements/
RUN pip install --no-cache-dir -r requirements/core.txt -r requirements/quant.txt -r requirements/serve.txt
COPY scripts/ scripts/

EXPOSE 8000
# Inside a container we must bind 0.0.0.0; publish the port to 127.0.0.1 on the host (see compose file).
ENTRYPOINT ["python", "scripts/serve_transformers.py", "--host", "0.0.0.0", "--port", "8000"]
CMD ["--model", "Qwen/Qwen2.5-0.5B-Instruct"]
