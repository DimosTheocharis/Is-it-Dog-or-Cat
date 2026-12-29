FROM python:3.14-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Cloud Run sets PORT
ENV PORT=8080

# "sh -c" runs the command in a shell. This is needed to replace $PORT with its value
# "exec" replaces the shell with uvicorn, so uvicorn receives Cloud Run's stop signal directly and can shut down cleanly.
CMD ["sh", "-c", "exec fastapi run main.py --host 0.0.0.0 --port $PORT"]
