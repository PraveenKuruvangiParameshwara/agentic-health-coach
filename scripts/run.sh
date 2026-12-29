#!/bin/bash
# ============================================================
# MyOura - Start All Services
# ============================================================

set -e

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_DIR"

echo "💍 Starting MyOura Health Intelligence Platform..."
echo ""

# Check .env exists
if [ ! -f ".env" ]; then
  echo "⚠️  .env not found. Copying from .env.example..."
  cp .env.example .env
  echo "✏️  Please edit .env with your API keys before proceeding."
  echo "   Required: OPENAI_API_KEY"
fi

# Check venv
if [ ! -d ".venv" ]; then
  echo "📦 Creating virtual environment..."
  python3 -m venv .venv
fi
source .venv/bin/activate

# Install deps if needed
if ! python -c "import fastapi" 2>/dev/null; then
  echo "📦 Installing dependencies..."
  pip install -r requirements.txt --quiet
fi

# Generate sample data if not exists
if [ ! -d "./data/sample" ]; then
  echo "📊 Generating sample health data..."
  python databricks/loaders/load_sample_data.py
fi

echo ""
echo "🚀 Starting services:"
echo "   FastAPI  → http://localhost:8000"
echo "   API Docs → http://localhost:8000/docs"
echo "   Dashboard → http://localhost:8501"
echo ""

# Start FastAPI in background
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload &
FASTAPI_PID=$!
echo "✅ FastAPI started (PID: $FASTAPI_PID)"

sleep 2

# Start Streamlit
streamlit run streamlit_app/app.py --server.port 8501 --server.headless true &
STREAMLIT_PID=$!
echo "✅ Streamlit started (PID: $STREAMLIT_PID)"

echo ""
echo "🎉 MyOura is running!"
echo "   Press Ctrl+C to stop all services"
echo ""

# Wait and handle shutdown
trap "echo ''; echo 'Shutting down...'; kill $FASTAPI_PID $STREAMLIT_PID 2>/dev/null; exit 0" INT TERM
wait
