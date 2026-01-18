FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /

# Install dependencies
RUN pip install --no-cache-dir \
    runpod~=1.7.6 \
    vllm>=0.6.0 \
    transformers>=4.40.0 \
    accelerate>=0.27.0 \
    huggingface_hub

# Model configuration
ENV MODEL_NAME="cyankiwi/Hermes-4-70B-AWQ-8bit"

# Point HuggingFace cache to network volume mount point
# RunPod mounts network volumes at /runpod-volume
ENV HF_HOME="/runpod-volume/huggingface"
ENV TRANSFORMERS_CACHE="/runpod-volume/huggingface"
ENV HUGGINGFACE_HUB_CACHE="/runpod-volume/huggingface"

# Copy handler
COPY src/handler.py /handler.py

# Do NOT download model here - it will download to network volume on first run
CMD ["python", "-u", "/handler.py"]