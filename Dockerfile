FROM python:3.13.5-slim
WORKDIR /app
COPY requirements_docker.txt .
RUN pip install --no-cache-dir -r requirements_docker.txt
COPY . .
ENV NUMBA_CACHE_DIR=/tmp/numba_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPJ_NUM_THREADS=1
RUN python -c "from server import build_demo_assets; build_demo_assets()" && python -m unittest discover -s tests -p test_experimental_matching.py && python -m unittest discover -s tests -p test_research_benchmark.py && python -m unittest discover -s tests -p test_refinement.py && python tests/smoke_hf.py
ARG INSTALL_EXPERIMENTAL=1
RUN if [ "$INSTALL_EXPERIMENTAL" = 1 ]; then (apt-get update && apt-get install -y --no-install-recommends build-essential cmake git curl ca-certificates ffmpeg libglib2.0-0 libsm6 libxext6 libxrender1 unzip util-linux && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir uv && bash experimental/install.sh) || echo "[experimental] installation unavailable; base codecs remain enabled"; fi
EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
