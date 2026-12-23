# Linux tools for exporting to ONNX and for scoring .pt files. Not part of the product.
# Needed because Windows Smart App Control blocks the onnx package and PyTorch on the laptop.
#
#   docker build -t boat-tools - < training/export.Dockerfile
#   docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.evaluate ...
FROM python:3.11-slim
RUN pip install --no-cache-dir uv \
 && uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 torchvision \
 && uv pip install --system --no-cache ultralytics==8.4.253 onnx==1.24.0 onnxslim==0.1.101 onnxruntime==1.32.0 \
 && uv pip uninstall --system opencv-python \
 && uv pip install --system --no-cache opencv-python-headless==5.1.0.95
RUN uv pip install --system --no-cache scipy==1.17.1 pycocotools==2.0.11
WORKDIR /work
