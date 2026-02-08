#!/bin/bash

# Quick Setup Script for Agentic RAG

echo "🚀 Setting up Agentic RAG System..."
echo ""

# Require Python 3.10+ for agno
python3 - <<'PY'
import sys
if sys.version_info < (3, 10):
    print("❌ Python 3.10+ is required. Please install a newer Python.")
    raise SystemExit(1)
PY

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "✅ Virtual environment created!"
echo ""
echo "To activate:"
echo "  source venv/bin/activate  # On macOS/Linux"
echo "  venv\\Scripts\\activate     # On Windows"
echo ""

# Create .env from example if it doesn't exist
if [ ! -f .env ]; then
    cp .env.example .env
    echo "📝 Created .env file from .env.example"
    echo "⚠️  Please edit .env and add your OPENAI_API_KEY"
else
    echo "✅ .env file already exists"
fi

echo ""
echo "Next steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Install dependencies: pip install -r requirements.txt"
echo "3. Edit .env and add your OPENAI_API_KEY"
echo "4. Add documents to documents/ folder"
echo "5. Index documents: python main.py index"
echo "6. Start chat: python main.py chat"
echo ""
echo "🎉 Setup complete!"
