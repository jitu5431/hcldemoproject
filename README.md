# Intelligent IT Ticket Analysis & Resolution Assistant

An assistant for IT support analysts. It takes an incoming ticket and does four things:

1. **Classifies** it by category, subcategory, priority and intent, each with a calibrated confidence score.
2. **Finds similar and duplicate** historical tickets, and explains why each one matched.
3. **Recommends a resolution** built only from resolved tickets and approved knowledge-base articles. Every step cites its source.
4. **Decides how far to trust the answer:** RECOMMEND, VERIFY, or ESCALATE to a human with clarifying questions.

The analyst can mark any result as useful, incorrect or unresolved. Every run is written to an audit trail.

The system only analyzes and recommends. It never closes tickets or writes to an ITSM tool.

| Deliverable | Where |
|---|---|
| Working prototype | FastAPI service (`app/`) + Streamlit analyst UI (`ui/`) |
| Evaluation report | [reports/EVAL_REPORT.md](reports/EVAL_REPORT.md) |
| Worked examples (3+) | [examples/](examples/) |
| Architecture and design trade-offs | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Dataset card (synthetic data, label provenance) | [data/processed/DATASET_CARD.md](data/processed/DATASET_CARD.md) |

---

## Quick start

Requirements: macOS or Linux, and [uv](https://docs.astral.sh/uv/) (`brew install uv`). uv installs Python 3.12 automatically.

```bash
make setup      # create .venv with Python 3.12 and install dependencies
make build      # generate the synthetic dataset → load SQLite + build BM25/embedding indexes → train the classifier
make test       # run the test suite

make api        # terminal 1: API on http://127.0.0.1:8000  (OpenAPI docs at /docs)
make ui         # terminal 2: analyst UI on http://localhost:8501

make eval       # regenerate reports/EVAL_REPORT.md
make examples   # regenerate examples/worked_example_*.md
```

The first `make build` downloads the sentence-transformers model `all-MiniLM-L6-v2` (about 90 MB) once. After that, everything runs offline.

### Optional: Claude-written recommendations
Without credentials, the app uses the **extractive** recommender: it reuses the steps of the dominant fix among similar resolved tickets, word for word. To let Claude write the resolution from the same evidence, sign in with one of:

```bash
ant auth login                 # or: export ANTHROPIC_API_KEY=...
```

Settings live in `.env` (copy `.env.example`):

- `LLM_ENABLED`, `LLM_CLASSIFIER_ENABLED`: turn the Claude features on or off.
- `LLM_MODEL`: default `claude-opus-5-5`.
- `LLM_EFFORT`: default `low`.
- Thresholds: `TAU_CLS`, `TAU_DUP`, `GATE_RECOMMEND`, `GATE_VERIFY`, `GATE_MIN_SIM`.

If the Claude call fails for any reason (no credentials, network error, refusal, invalid output), the run falls back to the extractive path, and `llm_meta.reason` says why.

---

## Using it

**UI** (`make ui`). Pick a role in the sidebar, then load one of the sample tickets or type your own.

- **Analyze:** decision banner, classification card, possible duplicates, recommended resolution with citations, similar tickets with match reasons, the evidence pack, and feedback buttons on every item.
- **Search:** free-text search with filters for application, category, status, assignment group, environment and date.
- **Audit log:** every run with its full record, plus JSONL/CSV export filtered by role.

**API** (`make api`, then open http://127.0.0.1:8000/docs):

```bash
curl -s -X POST localhost:8000/analyze -H 'content-type: application/json' -d '{
  "title": "GlobalProtect VPN says my password expired",
  "description": "Working from home, VPN says password expired and there is no option to change it.",
  "application": "GlobalProtect VPN", "role": "l1_analyst"}'
```

| Method | Path | Purpose |
|---|---|---|
| POST | `/analyze` | Full analysis (FR-01–FR-05, FR-08) |
| GET | `/tickets/search` | Search and filters (FR-07) |
| GET | `/tickets/{id}?role=` | Ticket detail. Returns 403 above the role's clearance |
| POST | `/feedback` | Mark classification, match or recommendation as useful, incorrect or unresolved (FR-06) |
| GET | `/runs`, `/runs/{id}`, `/runs/export` | Audit trail and export (FR-08) |
| GET | `/taxonomy`, `/health` | |

---

## How it works

```
ticket ─► redact PII ─► classify (calibrated LR + priority rules; LLM adjudication if low confidence)
       ─► hybrid retrieval: SQL filters + access control → BM25 (FTS5) ∥ MiniLM dense → RRF → metadata re-rank
       ─► evidence pack: top resolved tickets + approved KB, each with a source_id
       ─► recommend: Claude (structured output) or extractive  ─► server-side citation validation
       ─► confidence gate: RECOMMEND / VERIFY / ESCALATE  ─► audit record + analyst feedback
```

| Requirement | Implementation |
|---|---|
| FR-01 classification | `app/classifier/`: TF-IDF (word and character) plus MiniLM features, logistic regression calibrated per head (category, subcategory restricted to the predicted category, priority, intent). Priority rules can only *raise* priority. When category confidence is below `TAU_CLS`, Claude may re-pick, but only from the top 3 classes, and the confidence stays the classifier's own probability. |
| FR-02 similarity and duplicates | `app/retrieval/`: BM25 and dense search merged with Reciprocal Rank Fusion, then bonuses for same application, category and environment, and for recency. Every match lists its reasons and shared terms. A ticket is flagged as a possible duplicate when it is open, created within 7 days, has dense similarity ≥ `TAU_DUP` and the same application. |
| FR-03 recommendation | `app/recommender/`: the evidence pack goes to Claude with structured output, or to the extractive fallback. When the top resolved tickets disagree, both competing fixes are shown. |
| FR-04 traceability | Each step cites a `source_id`, a verbatim excerpt and a reason. `validator.py` checks that the ID is in the evidence pack and that the excerpt actually appears in that source (fuzzy match ≥ 90). Steps that fail are dropped, and the gate downgrades the result. |
| FR-05 confidence and fallback | `app/gate/confidence.py`: score = 0.30·classifier confidence + 0.35·best-match similarity + 0.20·evidence agreement + 0.15·citation validity. ESCALATE when there is no evidence, the evidence is insufficient, or the score is below 0.45. VERIFY for scores between 0.45 and 0.70, conflicting evidence, repaired citations, or a closest precedent with similarity below 0.60 (`GATE_MIN_SIM`). The LLM's own opinion never raises confidence. |
| FR-06 feedback | `POST /feedback` and UI buttons, stored per run and target. |
| FR-07 search and filters | Filters are applied in SQL **before** ranking. |
| FR-08 audit | The `analysis_runs` table holds the redacted input, classification, retrieved items with scores, evidence pack, recommendation, gate decision, LLM metadata and latency. `feedback` holds reviewer decisions. Export via JSONL/CSV. |
| Sensitive content | Emails, phone numbers, IPs and secrets are redacted before indexing, logging and any LLM call. Role-based clearance (`public` < `internal` < `restricted`) is enforced in the retrieval SQL, so restricted tickets never reach ranking, the LLM, the UI or exports for roles that may not see them. |

### Roles (simulated; no auth server in the prototype)
| Role | Can see |
|---|---|
| `l1_analyst`, `l2_engineer` | public + internal |
| `security_analyst` | public + internal + restricted (most Security tickets are restricted) |

---

## Key assumptions
- **Data is synthetic.** No dataset was supplied, so `data/generate/gen_synthetic.py` creates one: 1,761 tickets in 150 root-cause clusters, 43 KB articles, with seed 42 so every run produces identical files. Every row is marked `is_synthetic=1, label_source=generated`. It deliberately includes hard cases: keyword decoys, vague tickets, clusters with two conflicting fixes, out-of-scope tickets, and tickets where the same issue has a different priority. See the [dataset card](data/processed/DATASET_CARD.md). Metrics on synthetic data are optimistic.
- **Splits:** `history` is the searchable corpus and the training set, `val` is used for tuning thresholds, and `test` provides the reported numbers.
- **The reference "now"** for duplicate windows in evaluation is 2026-11-30T12:00:00, the dataset's fixed date.
- **One machine, one process, SQLite.** At this size (about 1.5k tickets) the embeddings fit in a numpy matrix, so no vector database is needed.

## Design trade-offs
- **Hybrid design rather than LLM-first.** The classifier and retrieval are deterministic and can each be evaluated on their own. The LLM only writes text from evidence the server has already chosen, and its citations are checked by code. Confidence comes from calibrated probabilities and retrieval signals, not from the model rating itself. The cost: more components than one big prompt.
- **Extractive fallback is always on.** The demo and the evaluation run with no API key. The cost: extractive steps are less polished than LLM-written steps.
- **Our own citation IDs rather than the API's native citations.** Native document citations can't be combined with structured output. Server-side checking of our own IDs gives the same guarantee and keeps the response typed.
- **Conflicting evidence leads to VERIFY, not ESCALATE.** This was measured on val: ESCALATE was too aggressive on clean tickets. See the architecture doc, §3.5.
- **Hybrid BM25 + dense retrieval.** It was chosen for robustness on exact identifiers such as error codes and ticket IDs. On this synthetic test split, **dense-only retrieval scored slightly higher** (MRR 0.978 vs 0.955), and the report shows the full ablation. On real data with more exact codes and jargon we would re-check this choice. Changing it is one argument (`mode=`).
- **Recall@k is capped** because each cluster has up to 12 relevant history tickets. The report therefore also gives hit@k, MRR and nDCG.

## Known limitations
See [reports/EVAL_REPORT.md](reports/EVAL_REPORT.md) for measured numbers and examples of failures. In short:

- Results come from synthetic data.
- The Claude path is unit-tested with a simulated client, but no credentials were available to evaluate it live.
- Some conflicting-fix clusters are missed when the top 5 matches all happen to share one fix.
- A few out-of-scope tickets still match something closely enough to get a recommendation.
- Roles are simulated; there is no real authentication.

## Project layout
```
app/
  api/           FastAPI app, routes (analyze, search, feedback, runs)
  core/          config, taxonomy.yaml, SQLite schema, redaction, embeddings
  classifier/    features, calibrated heads, priority rules, train/predict, LLM adjudicator
  retrieval/     index build, BM25, dense, RRF fusion, re-rank, search API
  recommender/   evidence pack, extractive recommender, Claude recommender, prompts, citation validator
  gate/          confidence gate
  audit/         run + feedback persistence, role-aware export
  pipeline.py    end-to-end analyze()
ui/              Streamlit analyst UI + HTTP client
data/generate/   synthetic dataset generator (seeded)
eval/            evaluation scripts + report and example generators
tests/           unit, API and end-to-end tests
docs/            architecture, data contract
```
