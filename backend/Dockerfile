FROM python:3.12-slim AS cbuild
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY native/similarity.c /src/similarity.c
RUN gcc -O2 -shared -fPIC -o /src/similarity.so /src/similarity.c

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# bake the embedding model into the image so runtime needs no network for embeddings
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"
COPY app app
COPY data data
COPY bench bench
COPY native native
COPY --from=cbuild /src/similarity.so native/similarity.so
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
