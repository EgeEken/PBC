FROM python:3.13.5-slim
WORKDIR /app
COPY requirements_docker.txt .
RUN pip install --no-cache-dir -r requirements_docker.txt
COPY . .
ENV NUMBA_CACHE_DIR=/tmp/numba_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPJ_NUM_THREADS=1
RUN python -c "from server import build_demo_assets; build_demo_assets()" && python tests/smoke_hf.py
EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
