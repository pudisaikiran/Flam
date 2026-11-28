FROM python:3.12-slim

WORKDIR /app

# Install download dependencies (pipeline itself uses pure Python stdlib and runs offline)
RUN pip install --no-cache-dir requests huggingface_hub

COPY . /app

# Ensure LF line endings and executable permissions for shell entrypoints
RUN sed -i 's/\r$//' download.sh run.sh && chmod +x download.sh run.sh

# Default command shows usage; override with ./download.sh or ./run.sh raw out
CMD ["bash", "-lc", "python -m unittest discover -s tests -v && echo 'Ready: run ./download.sh then ./run.sh raw out'"]
