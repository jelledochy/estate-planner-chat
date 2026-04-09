#!/bin/bash
set -e

echo "=========================================="
echo "RAG Monitoring Setup Script"
echo "=========================================="
echo ""

# Check if .env exists
if [ ! -f .env ]; then
    echo "Creating .env from template..."
    cp .env.example .env
    echo "✓ .env created. Please edit it with your settings."
    echo ""
fi

# Check if DATABASE_URL is set
if ! grep -q "DATABASE_URL=" .env; then
    echo "ERROR: DATABASE_URL not set in .env"
    echo "Please add: DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/rag_monitoring"
    exit 1
fi

echo "Starting PostgreSQL and Grafana..."
docker-compose -f docker-compose-monitoring.yml up -d

echo ""
echo "Waiting for PostgreSQL to be ready..."
sleep 5

echo "Installing Python dependencies..."
pip install -e .

echo ""
echo "=========================================="
echo "✓ Monitoring Setup Complete!"
echo "=========================================="
echo ""
echo "Services running:"
echo "  - PostgreSQL: localhost:5432"
echo "  - Grafana: http://localhost:3000 (admin/admin)"
echo ""
echo "Next steps:"
echo "1. Start backend: uvicorn backend.app.main:app --reload"
echo "2. Run a chat query to generate data"
echo "3. Set up Grafana dashboards (see MONITORING.md)"
echo ""
echo "Database tables are auto-created on first backend startup."
echo ""
