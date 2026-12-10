FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY scripts ./scripts
COPY data/figure_descriptions.json ./data/figure_descriptions.json
# The book PDF is mounted at run time:  -v "$PWD/data/Machine_Learning_Essentials.pdf:/app/data/Machine_Learning_Essentials.pdf"
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
