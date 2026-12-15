FROM python:3.9-slim-bookworm AS densepose
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.23.5 torch==1.10.2+cpu torchvision==0.11.3+cpu -f https://download.pytorch.org/whl/cpu/torch_stable.html
RUN pip install --no-cache-dir detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cpu/torch1.10/index.html
RUN pip install --no-cache-dir opencv-python-headless==4.8.1.78 scipy==1.10.1 Pillow==9.5.0 "av>=8.0.3,<13" --only-binary av
RUN git clone --depth 1 --branch v0.6 https://github.com/facebookresearch/detectron2 /tmp/d2 && mv /tmp/d2/projects/DensePose /usr/local/densepose && rm -rf /tmp/d2
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl', '/usr/local/densepose/model_final_162be9.pkl')"
RUN rm -rf /usr/local/lib/python3.9/site-packages/torch/test /usr/local/lib/python3.9/site-packages/torch/include /usr/local/lib/python3.9/site-packages/caffe2

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY --from=densepose /usr/local /opt/densepose
RUN printf '#!/bin/sh\nexport PYTHONHOME=/opt/densepose PYTHONPATH=/opt/densepose/densepose LD_LIBRARY_PATH=/opt/densepose/lib DENSEPOSE_HOME=/opt/densepose/densepose\nexec /opt/densepose/bin/python3.9 "$@"\n' > /usr/local/bin/densepose-python && chmod +x /usr/local/bin/densepose-python
ENV DENSEPOSE_PYTHON=/usr/local/bin/densepose-python
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip uninstall -y opencv-python polars polars-runtime-32 \
    && pip install --no-cache-dir --no-deps --force-reinstall opencv-python-headless==5.1.0.95 \
    && rm -rf /home/user/.local/lib/python3.12/site-packages/torch/test /home/user/.local/lib/python3.12/site-packages/torch/include
COPY --chown=user . .
ENV OMP_NUM_THREADS=2
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
