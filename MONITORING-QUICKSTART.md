# Quick Start: RAG Monitoring with PostgreSQL + Grafana

## 60-Second Setup

```bash
# 1. Copy environment template
cp .env.example .env

# 2. Edit .env with your PostgreSQL settings (or use defaults)
# DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/rag_monitoring

# 3. Start services
docker-compose -f docker-compose-monitoring.yml up -d

# 4. Install dependencies
pip install -e .

# 5. Start backend (from /workspace)
uvicorn backend.app.main:app --reload
```

## Verify It Works

```bash
# 1. Run a chat query
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Who purchased the property?", "top_k": 5}'

# 2. Check metrics endpoint
curl http://localhost:8000/api/monitoring/metrics

# 3. Open Grafana
# Go to http://localhost:3000 (admin/admin)
# Data source should auto-configure (PostgreSQL)
```

## What Gets Logged

Every chat query automatically stores:
- ✅ Question & Answer
- ✅ Retrieval method (semantic/keyword/hybrid)
- ✅ Model used (gpt-4o, gpt-4o-mini)
- ✅ Token counts & estimated cost
- ✅ Query latency
- ✅ Retrieved documents

## Monitoring Endpoints

| Endpoint | Purpose |
|----------|---------|
| `GET /api/monitoring/metrics` | Overall stats |
| `GET /api/monitoring/interactions` | Recent queries (time series) |
| `GET /api/monitoring/top-questions` | Most asked questions |
| `GET /api/monitoring/document-usage` | Most retrieved documents |
| `GET /api/monitoring/performance` | Latency & token stats |
| `GET /api/monitoring/cost-analysis` | Cost breakdown |
| `GET /api/monitoring/retrieval-comparison` | Compare semantic vs keyword vs hybrid |

## Sample Grafana Dashboard

### Panel 1: Query Count (Stat)
```sql
SELECT COUNT(*) as queries FROM rag_interactions
WHERE created_at > now() - interval '24 hours'
```

### Panel 2: Average Relevance (Gauge)
```sql
SELECT AVG(relevance_score) FROM interaction_evaluations
WHERE created_at > now() - interval '24 hours'
```

### Panel 3: Total Cost (Stat)
```sql
SELECT SUM(estimated_cost) as total_cost FROM rag_interactions
WHERE created_at > now() - interval '24 hours'
```

### Panel 4: Query Latency Over Time (Time Series)
```sql
SELECT
  created_at,
  AVG(query_duration_ms) as latency_ms
FROM rag_interactions
WHERE created_at > now() - interval '7 days'
GROUP BY DATE(created_at)
```

## Database Schema

Three main tables:
- `rag_interactions` - Main query log
- `retrieved_documents` - Documents retrieved per query
- `interaction_evaluations` - LLM-as-judge scores

See `MONITORING.md` for full schema details.

## Troubleshooting

### ❌ "Cannot connect to database"
```bash
# 1. Check PostgreSQL is running
docker ps | grep postgres

# 2. Verify connection string
echo $DATABASE_URL

# 3. Test manually
psql $DATABASE_URL -c "SELECT 1"
```

### ❌ "No monitoring data being logged"
```bash
# 1. Restart backend to reload environment
# 2. Run a test chat query
# 3. Check backend logs for errors
```

### ❌ "Grafana can't connect to PostgreSQL"
```
In Grafana → Data Sources → PostgreSQL:
- Host: postgres (not localhost)
- Port: 5432
- Database: rag_monitoring
- User: user
- Password: password
```

## Compare Retrieval Methods

Once you have data, compare methods:

```bash
# See metrics for each method
curl "http://localhost:8000/api/monitoring/metrics?retrieval_method=hybrid"
curl "http://localhost:8000/api/monitoring/metrics?retrieval_method=semantic"
curl "http://localhost:8000/api/monitoring/metrics?retrieval_method=keyword"
```

**Expected Results:**
- `semantic`: Good understanding, misses keywords
- `keyword`: Best for exact terms, less semantic
- `hybrid`: Best of both (usually highest relevance)

## Compare Model Costs

```bash
# Cost breakdown
curl http://localhost:8000/api/monitoring/cost-analysis
```

Response shows cost per model:
```json
{
  "by_model": {
    "gpt-4o": {
      "total_cost": 15.50,
      "avg_cost_per_query": 0.031,
      "queries": 500
    },
    "gpt-4o-mini": {
      "total_cost": 0.75,
      "avg_cost_per_query": 0.001,
      "queries": 750
    }
  }
}
```

## Next Steps

1. ✅ Services running
2. ✅ Chat queries logged
3. Create Grafana dashboards (use SQL queries above)
4. Set up alerts (high latency, low relevance)
5. Monitor daily metrics

See `MONITORING.md` for advanced dashboards and queries.
