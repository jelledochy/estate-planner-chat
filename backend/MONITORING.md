# RAG Monitoring & Analytics

Complete monitoring system for tracking RAG pipeline performance, costs, and quality using PostgreSQL and Grafana.

## Architecture

```
FastAPI Chat Endpoint
        ↓
Save to PostgreSQL
        ↓
Monitoring API (backend/app/routers/monitoring.py)
        ↓
Grafana Dashboards (REST API queries)
```

## What Gets Tracked

### 1. **RAG Interactions** (Table: `rag_interactions`)
- `user_question` - What the user asked
- `llm_answer` - What the LLM answered
- `retrieval_method` - "semantic", "keyword", or "hybrid"
- `llm_model` - "gpt-4o", "gpt-4o-mini", etc
- `prompt_tokens` - Tokens used in prompt
- `completion_tokens` - Tokens used in completion
- `total_tokens` - Total tokens
- `estimated_cost` - Dollar cost (USD)
- `query_duration_ms` - Query latency
- `created_at` - Timestamp

### 2. **Retrieved Documents** (Table: `retrieved_documents`)
- `document_id` - Which document was retrieved
- `rank` - 1st, 2nd, 3rd result, etc
- `relevance_score` - Later filled by LLM-as-judge (0-100)
- `is_answer_source` - Does this doc contain the answer?

### 3. **LLM-as-Judge Evaluations** (Table: `interaction_evaluations`)
- `relevance_score` - How relevant were retrieved docs (0-100)
- `answer_found` - Was an answer found?
- `judge_model` - Which judge model scored this

## Quick Start

### 1. Configure Database Connection

Create `.env` in `/workspace/`:

```env
# PostgreSQL Monitoring Database
DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/rag_monitoring

# Existing settings...
OPENAI_API_KEY=sk-...
OPENAI_CHAT_MODEL=gpt-4o-mini
```

### 2. Set Up PostgreSQL

```bash
# Option A: Docker
docker run --name rag_monitoring \
  -e POSTGRES_USER=user \
  -e POSTGRES_PASSWORD=password \
  -e POSTGRES_DB=rag_monitoring \
  -p 5432:5432 \
  postgres:15

# Option B: Use existing PostgreSQL instance
psql -U postgres -c "CREATE DATABASE rag_monitoring;"
psql -d rag_monitoring -U postgres -c "CREATE USER user WITH PASSWORD 'password';"
psql -d rag_monitoring -U postgres -c "GRANT ALL PRIVILEGES ON DATABASE rag_monitoring TO user;"
```

### 3. Start Backend

The database tables are created automatically on app startup:

```bash
cd /workspace
source .venv/bin/activate
pip install -e .
uvicorn backend.app.main:app --reload
```

### 4. Run a Chat Query

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Who purchased the property?",
    "top_k": 5
  }'
```

Data is now logged to PostgreSQL!

### 5. Check Monitoring Endpoints

```bash
# Get overall metrics
curl http://localhost:8000/api/monitoring/metrics

# Get recent interactions (for time series)
curl http://localhost:8000/api/monitoring/interactions?limit=100

# Get cost analysis
curl http://localhost:8000/api/monitoring/cost-analysis

# Get most asked questions
curl http://localhost:8000/api/monitoring/top-questions?limit=10

# Get document usage
curl http://localhost:8000/api/monitoring/document-usage?limit=20

# Compare retrieval methods
curl http://localhost:8000/api/monitoring/retrieval-comparison
```

## Grafana Setup

### 1. Add PostgreSQL Data Source

1. Open Grafana: http://localhost:3000
2. Configuration → Data Sources → Add
3. Choose PostgreSQL
4. Configure:
   ```
   Host: localhost:5432
   Database: rag_monitoring
   User: user
   Password: password
   ```
5. Save & Test

### 2. Create Dashboards

#### Dashboard 1: Overview Metrics

**Panel 1: Query Count (Stat)**
```sql
SELECT COUNT(*) as queries FROM rag_interactions
WHERE created_at > now() - interval '24 hours'
```

**Panel 2: Average Relevance Score (Gauge)**
```sql
SELECT AVG(relevance_score) FROM interaction_evaluations
WHERE created_at > now() - interval '24 hours'
```

**Panel 3: Total Cost (Stat)**
```sql
SELECT SUM(estimated_cost) as total_cost FROM rag_interactions
WHERE created_at > now() - interval '24 hours'
```

#### Dashboard 2: Performance Over Time

**Panel 1: Query Latency (Time Series)**
```sql
SELECT
  created_at,
  AVG(query_duration_ms) as avg_latency_ms
FROM rag_interactions
WHERE created_at > now() - interval '7 days'
GROUP BY DATE(created_at)
ORDER BY created_at
```

**Panel 2: Token Usage (Time Series)**
```sql
SELECT
  DATE(created_at) as date,
  SUM(total_tokens) as total_tokens,
  AVG(total_tokens) as avg_tokens
FROM rag_interactions
WHERE created_at > now() - interval '7 days'
GROUP BY DATE(created_at)
ORDER BY date
```

#### Dashboard 3: Retrieval Method Comparison

**Panel 1: Relevance by Method (Bar Chart)**
```sql
SELECT
  retrieval_method,
  AVG(ie.relevance_score) as avg_relevance,
  COUNT(ri.id) as num_queries
FROM rag_interactions ri
LEFT JOIN interaction_evaluations ie ON ri.id = ie.interaction_id
WHERE ri.created_at > now() - interval '7 days'
GROUP BY ri.retrieval_method
```

**Panel 2: Cost by Method (Pie Chart)**
```sql
SELECT
  retrieval_method,
  SUM(estimated_cost) as total_cost
FROM rag_interactions
WHERE created_at > now() - interval '7 days'
GROUP BY retrieval_method
```

#### Dashboard 4: Document Usage

**Panel 1: Top Retrieved Documents (Table)**
```sql
SELECT
  document_id,
  filename,
  COUNT(*) as retrieval_count,
  AVG(relevance_score) as avg_relevance
FROM retrieved_documents
GROUP BY document_id, filename
ORDER BY retrieval_count DESC
LIMIT 20
```

#### Dashboard 5: Cost Analysis

**Panel 1: Cost by Model (Bar Chart)**
```sql
SELECT
  llm_model,
  COUNT(*) as queries,
  SUM(estimated_cost) as total_cost,
  AVG(estimated_cost) as avg_cost_per_query
FROM rag_interactions
WHERE created_at > now() - interval '30 days'
GROUP BY llm_model
```

**Panel 2: Cost Trend (Time Series)**
```sql
SELECT
  DATE(created_at) as date,
  SUM(estimated_cost) as daily_cost
FROM rag_interactions
WHERE created_at > now() - interval '30 days'
GROUP BY DATE(created_at)
ORDER BY date
```

## Monitoring API Endpoints

### Health Check
```
GET /api/monitoring/health
```

Returns database connectivity status.

### Metrics
```
GET /api/monitoring/metrics?retrieval_method=hybrid&llm_model=gpt-4o-mini
```

Returns aggregated metrics:
```json
{
  "num_interactions": 250,
  "avg_relevance": 82.3,
  "answer_found_rate": 0.92,
  "avg_tokens": 450,
  "total_tokens": 112500,
  "total_cost": 2.25,
  "avg_cost": 0.009,
  "avg_duration_ms": 1250.5
}
```

### Recent Interactions (Time Series)
```
GET /api/monitoring/interactions?limit=100&retrieval_method=hybrid
```

Returns recent queries with all metrics for time series visualization.

### Top Questions
```
GET /api/monitoring/top-questions?limit=10
```

Returns most frequently asked questions.

### Document Usage
```
GET /api/monitoring/document-usage?limit=20
```

Returns most frequently retrieved documents with average relevance.

### Performance Stats
```
GET /api/monitoring/performance
```

Returns query latency and token usage statistics.

### Cost Analysis
```
GET /api/monitoring/cost-analysis
```

Returns cost breakdown by model and retrieval method.

### Retrieval Comparison
```
GET /api/monitoring/retrieval-comparison
```

Compares metrics across semantic, keyword, and hybrid retrieval.

## Database Schema

### rag_interactions
```sql
CREATE TABLE rag_interactions (
  id SERIAL PRIMARY KEY,
  user_question TEXT NOT NULL,
  llm_answer TEXT NOT NULL,
  retrieval_method VARCHAR(50) NOT NULL,
  llm_model VARCHAR(100) NOT NULL,
  top_k INTEGER DEFAULT 5,
  created_at TIMESTAMP DEFAULT NOW(),
  query_duration_ms FLOAT,
  prompt_tokens INTEGER,
  completion_tokens INTEGER,
  total_tokens INTEGER,
  estimated_cost FLOAT,
  
  INDEX idx_created_at_retrieval (created_at, retrieval_method),
  INDEX idx_created_at_model (created_at, llm_model)
);
```

### retrieved_documents
```sql
CREATE TABLE retrieved_documents (
  id SERIAL PRIMARY KEY,
  interaction_id INTEGER NOT NULL REFERENCES rag_interactions(id),
  document_id VARCHAR(255) NOT NULL,
  chunk_id VARCHAR(255) NOT NULL,
  document_type VARCHAR(100),
  filename VARCHAR(255),
  rank INTEGER NOT NULL,
  page_numbers JSON,
  excerpt TEXT,
  relevance_score FLOAT,
  is_answer_source INTEGER,
  created_at TIMESTAMP DEFAULT NOW(),
  
  INDEX idx_interaction_rank (interaction_id, rank)
);
```

### interaction_evaluations
```sql
CREATE TABLE interaction_evaluations (
  id SERIAL PRIMARY KEY,
  interaction_id INTEGER UNIQUE NOT NULL REFERENCES rag_interactions(id),
  judge_model VARCHAR(100) NOT NULL,
  relevance_score FLOAT NOT NULL,
  answer_found INTEGER NOT NULL,
  reasoning TEXT,
  judge_prompt_tokens INTEGER,
  judge_completion_tokens INTEGER,
  created_at TIMESTAMP DEFAULT NOW()
);
```

## Cost Estimation

Costs are estimated based on OpenAI token pricing (as of 2024):

```python
def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    if model == "gpt-4o":
        return (prompt_tokens * 0.000005) + (completion_tokens * 0.000015)
    elif model == "gpt-4o-mini":
        return (prompt_tokens * 0.00000015) + (completion_tokens * 0.0000006)
    return 0.0
```

Update pricing in `app/services/llm_service.py` if rates change.

## Troubleshooting

### No data being logged

1. Check DATABASE_URL in `.env`:
   ```bash
   echo $DATABASE_URL
   ```

2. Verify database connectivity:
   ```bash
   psql $DATABASE_URL -c "SELECT 1"
   ```

3. Check logs for database errors:
   ```bash
   # View app logs
   docker logs <container_id>
   ```

### Grafana can't connect to PostgreSQL

1. Verify PostgreSQL is running:
   ```bash
   psql -h localhost -U user -d rag_monitoring -c "SELECT 1"
   ```

2. Check firewall: PostgreSQL must be accessible on port 5432

3. In Grafana, test connection in Data Source settings

### Monitoring endpoints return empty

1. Run a chat query first to generate data
2. Wait a moment for data to be committed
3. Check if database tables are created:
   ```bash
   psql $DATABASE_URL -c "\dt"
   ```

## Advanced Usage

### Export Data

```bash
# Export to CSV
psql $DATABASE_URL -c "
  COPY rag_interactions TO STDOUT WITH CSV HEADER
" > interactions.csv

# Use in analysis
pandas.read_csv("interactions.csv")
```

### Raw SQL Queries

```python
from app.monitoring.database import get_db_service

db = get_db_service()
session = db.get_session()

# Custom query
result = session.query(RAGInteraction).filter(
    RAGInteraction.created_at > datetime.now() - timedelta(days=7)
).all()
```

### Alert Setup (Grafana)

Set up alerts on:
- High latency (avg_duration_ms > 5000)
- Low relevance (avg_relevance < 50)
- High cost (daily_cost > threshold)

## Next Steps

1. ✅ Set up PostgreSQL database
2. ✅ Configure DATABASE_URL in .env
3. ✅ Start backend (tables auto-created)
4. ✅ Run chat queries to generate data
5. ✅ Set up Grafana dashboards
6. ✅ Create alerts for key metrics
7. Monitor and optimize based on dashboards
