FROM python:3.10-slim

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local.bin:$PATH"

WORKDIR /app

COPY --chown=user space/requirements.txt .
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir "torch==2.14.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user qriosera ./qriosera
COPY --chown=user serve ./serve
COPY  --chown=user tokenizer ./tokenizer

CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "7860"]
