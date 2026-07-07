# Velaro Backend

This project implements a FastAPI-based backend for Velaro, an AI-powered agent system.

## Setup & Installation

### Prerequisites
- Python 3.13+
- pip (Python package installer)

### Installation Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd backend
   ```

2. **Create a virtual environment**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### ARIZEOpel Configuration

To enable ML monitoring with Arize Phoenix, you need to configure `arize-phoenix`:

```python
# backend/arize_otel.py
import os

# Create logger
arize_logger = ArizePhoenixLogger.configure(
    space_key=os.environ["ARIZEOpel_SPACE_KEY"],    # Required
    api_key=os.environ["ARIZEOpel_API_KEY"] or None, # Optional
    batch_size=os.environ["ARIZEOpel_BATCH_SIZE"] or None, # Optional
    batch_interval=os.environ["ARIZEOpel_BATCH_INTERVAL"] or None, # Optional
    trace_sample_rate=100,                              # Optional
    model_id="my-model-1",                              # Required
)
```

## Running the Server

Start the development server using `uvicorn`:

```bash
uvicorn main:app --reload
```

The server will be available at `http://localhost:8000`.

## Project Structure

- `main.py`: FastAPI application entry point
- `arize_otel.py`: Arize Phoenix OTEL logger configuration
- `rag.py`: RAG (Retrieval-Augmented Generation) utilities
- `utils.py`: General utility functions
- `requirements.txt`: Project dependencies
- `pyproject.toml`: Project metadata and build configuration
