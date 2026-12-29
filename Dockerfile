FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 HF_HOME=/opt/hf
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Model disimpan di dalam image supaya instance baru tidak mengunduhnya lagi.
COPY tools ./tools
RUN python -c "from tools.models import Embedder, Reranker; Embedder(); Reranker()"

COPY app.py agent.py quota.py ./
COPY .streamlit/config.toml ./.streamlit/
COPY contoh/modul-sensor-dan-pid.pdf ./contoh/

RUN useradd --create-home app && chown -R app /opt/hf
USER app
ENV HF_HUB_OFFLINE=1 PORT=8080
EXPOSE 8080
CMD exec streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true
