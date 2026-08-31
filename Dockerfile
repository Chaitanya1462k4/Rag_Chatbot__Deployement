FROM python:3.11-slim

WORKDIR /app

# Install dependencies first
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy Streamlit application
COPY streamlit_tfid.py .

# Copy company documents
COPY data/ ./data/

# Expose Streamlit port
EXPOSE 10000

# Run Streamlit
CMD ["streamlit", "run", "streamlit_tfid.py", "--server.port=10000", "--server.address=0.0.0.0"]