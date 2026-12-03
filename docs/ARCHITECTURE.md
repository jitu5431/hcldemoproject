# Intelligent IT Ticket Analysis & Resolution Assistant — Architecture

Status: design (pre-implementation) · Date: 2026-12-03

---

## 1. Context

### 1.1 Starting point
- The workspace is empty, so this is a greenfield build. The only constraint is the hackathon brief.
- Local machine: macOS, with Python 3.14 as the system Python. **Use a Python 3.12 virtualenv** (via `uv`) because PyTorch and sentence-transformers wheels are most reliable there.

### 1.2 Requirements mapped to design

| ID | Requirement | Where it lives in the design |
|---|---|---|
| FR-01 | Category, subcategory, priority and intent from a taxonomy, with a confidence score | `classifier/`: calibrated ML model, rules that raise priority, and the LLM for low-confidence cases |
| FR-02 | Rank similar or duplicate tickets using title, description, symptoms, service and metadata | `retrieval/`: BM25 + dense vectors, merged with RRF, then re-ranked by metadata |
| FR-03 | One or more resolution paths taken from resolved tickets or approved knowledge | `recommender/`: an evidence pack goes to an LLM with a structured output, or to an extractive fallback |
| FR-04 | Source, excerpt and reason for every item | Each evidence item has an ID, each recommended step cites IDs, and the server checks the citations |
| FR-05 | Flag low confidence, avoid unsupported claims, escalate | `gate/`: combined confidence leads to RECOMMEND, VERIFY or ESCALATE |
| FR-06 | Analyst marks results useful, incorrect or unresolved | `POST /feedback` and buttons in the UI |
| FR-07 | Filters on app, category, date, status, group and environment | SQL `WHERE` applied **before** ranking |
| FR-08 | Audit of input, prediction, evidence, recommendation and reviewer decision | An `analysis_runs` table plus JSONL export |
| Scope | Analyze and recommend only. No auto-closure and no ITSM writes | Read-only system. Nothing writes back to any ITSM |
| Scope | Sensitive content and access restrictions | Redacted before indexing or sending to the LLM, plus role-based filtering on the `sensitivity` field |
| Scope | Synthetic data and generated labels must be marked | An `is_synthetic` / `label_source` column on every row, and a dataset card in the README |

### 1.3 Non-functional targets (prototype)
- Analysis latency: about 1 s without the LLM, under 10 s with it. Dataset size: 1–5k historical tickets, held in memory.
- Runs offline in no-LLM mode, so the demo still works if the API is down or no API key is set.
- Deterministic and reproducible evaluation with fixed seeds and versioned model artifacts.

### 1.4 Assumptions (you can change these)
1. **Python** for everything (FastAPI + Streamlit).
2. No dataset is supplied, so **we generate a synthetic one** with known duplicate clusters and gold labels. A public Kaggle IT-ticket dataset can be added later.
3. LLM: Claude through the official `anthropic` Python SDK, model `claude-opus-5-5`. The LLM is optional at runtime.
4. A single-node prototype with SQLite. No auth server. Roles are simulated with a user picker in the UI.

---

## 2. Options considered

| | A. Classical only | **B. Hybrid: ML + retrieval + grounded LLM (recommended)** | C. LLM-first agent |
|---|---|---|---|
| How it works | Calibrated ML classifier, hybrid retrieval, then an extractive recommendation (vote over resolution notes from the top matches) | Same as A for classification and retrieval, then an LLM writes the resolution **only from the retrieved evidence**. The server checks the citations. A is the automatic fallback | The LLM classifies, calls search tools itself, and writes the answer |
| Explainability | High | High: every step cites an evidence ID and the server checks it | Medium: the LLM decides what to search |
| Confidence calibration | Good (calibrated probabilities) | Good: ML probabilities plus retrieval signals, not the LLM's own rating | Weak: an LLM's self-reported confidence is poorly calibrated |
| Answer quality on novel wording | Fair | Good | Good |
| Cost and latency | Free, about 100 ms | 1 LLM call per ticket (2 when confidence is low) | Several calls per ticket |
| How easy to evaluate | Easy | Easy: each stage is measured separately | Hard: stages are mixed together |
| Hackathon risk | Low, but answers look less impressive | Low to medium, and A runs underneath as a safety net | Medium to high |
| Effort | About 1.5 days | About 2.5–3 days | About 2 days, plus a lot of evaluation work |

---

## 3. Recommendation: Option B

Option B scores best on what the brief measures: classification quality, retrieval quality, traceability and calibrated fallback. It still produces readable answers that impress judges. The classifier and retrieval stay deterministic and can be evaluated in isolation, so the LLM only writes text and checks nothing. Option A is built first and stays as the fallback, which gives you a working demo early and an ablation story for the evaluation report.

### 3.1 Component diagram

```mermaid
flowchart LR
  UI[Streamlit Analyst UI] -->|HTTP| API[FastAPI]
  API --> PRE[Preprocess + PII redaction]
  PRE --> CLS[Classifier<br/>calibrated LR + priority rules]
  PRE --> RET[Hybrid Retriever<br/>BM25 + dense + RRF + metadata rerank]
  CLS -->|category hint| RET
  RET --> EP[Evidence Pack builder<br/>tickets + KB, ACL-filtered]
  EP --> REC{Recommender}
  REC -->|LLM available| LLM[Claude: grounded synthesis<br/>structured output]
  REC -->|no LLM / error| EXT[Extractive fallback]
  LLM --> VAL[Citation validator]
  EXT --> GATE
  VAL --> GATE[Confidence gate<br/>RECOMMEND / VERIFY / ESCALATE]
  CLS --> GATE
  GATE --> API
  API --> DB[(SQLite: tickets, kb, runs, feedback)]
  API --> AUD[Audit log + export]
  UI -->|feedback| API
```

### 3.2 Request flow for `POST /analyze`

1. **Normalize and redact.** Join `title + description + symptoms`. Mask emails, phone numbers, IPs, hostnames that match a secret pattern, and tokens that look like passwords. The redacted text is the only text that gets indexed, logged or sent to the LLM.
2. **Classify (FR-01).**
   - Features: TF-IDF (word and character n-grams) concatenated with a MiniLM embedding.
   - Separate heads: `category`, `subcategory` (restricted to the children of the predicted category), `priority` and `intent` (incident / service request / question).
   - Logistic regression wrapped in `CalibratedClassifierCV`. The confidence score is the calibrated top-1 probability, and the margin (top-1 minus top-2) is also recorded.
   - Priority rules can only **raise** priority, for example "production down", "all users" or "security breach". When a rule fires, it is recorded as the reason.
   - If category confidence is below `τ_cls` (default 0.55), an LLM adjudicator picks from the top-3 classes using a structured output restricted to the taxonomy. Both predictions are logged.
3. **Retrieve (FR-02, FR-07).**
   - SQL pre-filter: the user's filters **and** the access-control rule `sensitivity <= role clearance`. Restricted rows never enter the candidate set.
   - BM25 (SQLite FTS5) top 50 and dense cosine (MiniLM, numpy matrix) top 50 are merged with **Reciprocal Rank Fusion**.
   - Metadata re-rank on the merged list: a bonus for the same application or service, the same predicted category and the same environment, plus a small recency decay.
   - Each match is returned with a `match_explanation`: dense similarity, BM25 rank, the fields that matched and the terms they share. Judges can see *why* it matched, not just a raw keyword overlap.
   - **Duplicate flag:** the candidate is an open ticket created within 7 days, dense similarity is at least `τ_dup` (around 0.85) and the service is the same.
4. **Build the evidence pack.** Take the top 5 *resolved* similar tickets and the top 3 KB articles (hybrid search over the KB). Each item gets a stable ID such as `T-10432` or `KB-017` and a trimmed resolution excerpt.
5. **Recommend (FR-03, FR-04).**
   - **LLM path:** one call with a structured output (schema in §3.4). The prompt rules are: use only the supplied evidence, cite IDs for each step, and return `insufficient_evidence` if the evidence is weak or contradictory.
   - **Validator:** every cited ID must exist in the pack, and every quoted excerpt must fuzzy-match (at least 0.9) text in that source. A step that fails is dropped, and the recommendation is marked `citation_repairs > 0`.
   - **Extractive fallback** (no API key, error or refusal): group the resolution notes of the top resolved matches, and return the most common resolution path with its supporting ticket IDs.
6. **Confidence gate (FR-05).** Detailed in §3.5.
7. **Persist (FR-08).** Write an `analysis_runs` row and return the response. Reviewer feedback is attached to the same run later.

### 3.3 Data model (SQLite)

```sql
tickets(
  ticket_id TEXT PK, title, description, symptoms,
  application, affected_service, environment,       -- prod/uat/dev
  category, subcategory, priority, intent,
  status, assignment_group, created_at, resolved_at,
  resolution_notes, root_cause, kb_refs,            -- JSON list
  cluster_id,                                       -- gold duplicate group (eval only)
  sensitivity,                                      -- public|internal|restricted
  is_synthetic BOOL, label_source                   -- 'generated'|'human'|'rule'
)
kb_articles(kb_id PK, title, body, application, category, approved BOOL, sensitivity)
analysis_runs(
  run_id PK, created_at, user_role, input_redacted JSON,
  classification JSON,         -- labels, confidences, margins, rule hits, model_version
  retrieved JSON,              -- [{id, rrf, dense, bm25_rank, reasons}]
  evidence_pack JSON,
  recommendation JSON,         -- steps + citations, mode: llm|extractive|none
  gate JSON,                   -- decision, score, contributing signals
  llm_meta JSON,               -- model, tokens, latency, stop_reason
  latency_ms
)
feedback(
  feedback_id PK, run_id FK, target_type,   -- classification|match|recommendation
  target_id, verdict,                       -- useful|incorrect|unresolved
  corrected_value, comment, reviewer, created_at
)
```

Dense vectors are stored in `artifacts/embeddings.npy` together with an ID index. At this dataset size a vector database adds nothing.

### 3.4 API contracts (FastAPI)

| Method | Path | Purpose |
|---|---|---|
| POST | `/analyze` | `{title, description, symptoms?, application?, environment?, filters?, role}` → `AnalysisResult` |
| GET | `/tickets/search` | Free text plus filters (FR-07), paginated |
| GET | `/tickets/{id}` | Ticket detail (respects access control) |
| POST | `/feedback` | `{run_id, target_type, target_id, verdict, corrected_value?, comment?}` |
| GET | `/runs/{run_id}` | Full audit record |
| GET | `/runs/export?format=jsonl\|csv` | Audit export, redacted according to role |
| GET | `/taxonomy`, `/health` | |

`AnalysisResult` and the LLM output schema (Pydantic, also used for structured output):

```python
class Citation(BaseModel):
    source_id: str            # must be in the evidence pack
    excerpt: str              # verbatim span from the source
    reason: str               # why it supports this step

class ResolutionStep(BaseModel):
    action: str
    citations: list[Citation]  # >= 1

class ResolutionPath(BaseModel):
    title: str
    steps: list[ResolutionStep]
    applies_when: str

class LLMRecommendation(BaseModel):
    status: Literal["recommended", "insufficient_evidence", "conflicting_evidence"]
    paths: list[ResolutionPath]           # ranked, 0..3
    clarifying_questions: list[str]       # used when status != recommended
```

### 3.5 Confidence gate

```
score = 0.30·cls_conf + 0.35·top_match_sim + 0.20·evidence_agreement + 0.15·citation_validity
evidence_agreement = share of the top-5 resolved matches whose resolution falls in the same group as the chosen path
```

| Condition | Decision | What the analyst sees |
|---|---|---|
| score ≥ 0.70 and LLM status = recommended | **RECOMMEND** | Ranked paths with evidence |
| 0.45 ≤ score < 0.70, citation repairs > 0, or **conflicting evidence** | **VERIFY** | Paths shown with a "verify before acting" banner. With conflicting evidence, both competing fixes and clarifying questions are shown |
| score < 0.45, no matches, or status insufficient_evidence | **ESCALATE** | No fix is suggested. Shows clarifying questions, the suggested assignment group and why it escalated |

The weights and thresholds are tuned on a validation split, not the test split. Calibration is reported in the evaluation.

**Implementation note (changed after measuring):**
- *Original design:* conflicting evidence led to ESCALATE.
- *Finding on the val split:* reworded write-ups of the *same* fix were split into "conflicting" groups. The cause was a grouping threshold of 0.80, while same-fix resolution-note pairs have p05 = 0.64 and different-fix pairs a median of 0.61. That threshold escalated 13 of 80 clean tickets.
- *Fix:* the threshold is now 0.65 (`GROUP_SIM` in `app/recommender/evidence.py`), and conflicting evidence maps to VERIFY, showing both paths and clarifying questions. The brief accepts a low-confidence response or a clarification request for contradictory evidence. On val, clean tickets now never escalate.

### 3.6 Claude integration details
- SDK: the `anthropic` Python package. Model `claude-opus-5-5`, set with `output_config={"effort": "low"}` because this is mostly a writing task. Raise effort only if evaluation shows it helps. Default `max_tokens` is 4000.
- Use `client.messages.parse(...)` with the Pydantic schema for a structured output. Do **not** use the API's native document citations here, because they cannot be combined with structured output. Citations are our own IDs and the server checks them (§3.2 step 5).
- Prompt caching: the system prompt, taxonomy and rules form a stable prefix. The evidence pack and the ticket go after it.
- Refusals: check `stop_reason` before reading the content, enable server-side `fallbacks: "default"`, and if the call still fails, fall back to the extractive path.
- Thinking cannot be disabled on Opus 5.5. Control cost with `effort`. Forced `tool_choice` is not supported, so use structured output instead.
- Authentication: `ant auth login` or `ANTHROPIC_API_KEY`. If neither is present, the app runs in extractive-only mode.

### 3.7 Security and privacy
- Redact before indexing, before sending to the LLM and before logging.
- Enforce access control in the retrieval SQL so restricted tickets never reach ranking, the LLM, the UI or exports.
- Exports apply the same role filter.
- The LLM sees only redacted, access-filtered evidence. No ticket content is ever used for training.

### 3.8 Project layout

```
hclproject/
  app/
    api/            main.py, routes_*.py, schemas.py
    core/           config.py, taxonomy.yaml, redaction.py, db.py
    classifier/     features.py, train.py, predict.py, priority_rules.py
    retrieval/      bm25.py, dense.py, fusion.py, rerank.py, index_build.py
    recommender/    evidence.py, llm.py, prompts.py, validator.py, extractive.py
    gate/           confidence.py
    audit/          runs.py, export.py
  ui/               streamlit_app.py
  data/
    generate/       gen_synthetic.py (seeded), templates/
    raw/ processed/ (tickets.csv, kb.jsonl, splits/)
  eval/             eval_classification.py, eval_retrieval.py, eval_recommendation.py,
                    eval_fallback.py, report.py → reports/EVAL_REPORT.md
  examples/         worked_example_{1,2,3}.md (generated from real runs)
  tests/            unit + API tests
  docs/ARCHITECTURE.md  README.md  pyproject.toml  Makefile
```

### 3.9 Synthetic dataset design
- About 1,500 historical tickets plus 40 KB articles. About 300 held-out tickets are split into validation and test sets.
- Taxonomy: around 7 categories and 25 subcategories (Access, Application, Network, Email/Collab, Hardware, Infra/Config, Security). Priority P1–P4 comes from impact × urgency.
- Built from **duplicate clusters**: each root cause produces 3–8 tickets with paraphrased wording, different reporters and the same resolution. `cluster_id` is the gold answer for retrieval.
- **Hard cases on purpose:**
  - Keyword decoys, for example "Outlook password expired" vs "VPN password expired".
  - Near-miss priorities, for example a single user vs all users.
  - Vague tickets ("it's not working").
  - Clusters with conflicting resolutions.
  - Out-of-taxonomy tickets.

  These cases drive the fallback evaluation and the decoy metric.
- Every row is marked `is_synthetic=1, label_source='generated'`. This is documented in the README and the evaluation report as the brief requires.
- Generation: seeded templates plus paraphrasing, optionally done by the LLM once offline and committed to the repo, so the demo never depends on generating data live.

---

## 4. Implementation plan

Each step leaves a runnable system.

| # | Step | Main files | How to check it |
|---|---|---|---|
| 1 | Scaffold: uv + Python 3.12, `pyproject`, `Makefile`, config, taxonomy | `pyproject.toml`, `app/core/*` | `make test` passes on an empty suite. `uvicorn` `/health` returns 200 |
| 2 | Synthetic data generator, splits and dataset card | `data/generate/*` | Row counts are right. Each cluster has 3 or more tickets. Decoys are present. Re-running with the same seed gives a byte-identical file |
| 3 | DB load, redaction, FTS5 and embedding index | `core/db.py`, `redaction.py`, `retrieval/index_build.py` | Redaction unit tests (emails, IPs, tokens). Index row count equals ticket count |
| 4 | Hybrid retrieval, re-rank, filters, access control and match explanations, plus `/tickets/search` | `retrieval/*`, `api/routes_search.py` | `eval_retrieval.py`: Recall@5, MRR, nDCG@10 and decoy rate for BM25 vs dense vs hybrid. Test that restricted rows never come back |
| 5 | Classifier training, calibration and priority rules | `classifier/*` | `eval_classification.py`: macro-F1, confusion matrix, P1 recall, reliability plot |
| 6 | Evidence pack, extractive recommender, gate, then `/analyze` and audit end to end | `recommender/evidence.py`, `extractive.py`, `gate/*`, `audit/*` | **First full working demo, with no LLM.** API tests. The audit row holds every field FR-08 lists |
| 7 | Streamlit UI: analyze, matches with explanations, recommendation with evidence, gate banner, feedback, filters, audit viewer | `ui/streamlit_app.py` | Run the demo manually. Feedback rows are saved |
| 8 | LLM recommender (structured output), citation validator, LLM classifier for low-confidence cases | `recommender/llm.py`, `prompts.py`, `validator.py` | Validator unit tests with forged IDs and excerpts. Integration test with a mocked client. A smoke test calls the live API |
| 9 | Evaluation suite and report: recommendation usefulness (LLM-as-judge with a rubric on a sample, plus manual review of about 20), fallback set (escalation rate on hard cases vs false escalation on clean ones), traceability (share of steps with valid citations) | `eval/*`, `reports/EVAL_REPORT.md` | `make eval` reproduces every number |
| 10 | Three worked examples (clean RECOMMEND, VERIFY with a near-duplicate, ESCALATE on a vague or conflicting ticket), README, demo script | `examples/*`, `README.md` | Examples are made from real `/analyze` runs and link to their `run_id` |

Feature flags in `.env`: `LLM_ENABLED`, `LLM_CLASSIFIER_ENABLED`, `TAU_CLS`, `TAU_DUP` and the gate thresholds. Rollback means turning the LLM flag off, which leaves the classical-only system.

---

## 5. Risks and open questions

| Risk | Mitigation |
|---|---|
| Synthetic data is too easy, so metrics look inflated | Hard negatives and decoys built in. Ablations reported. Limitations stated honestly. Validate on a public dataset if time allows |
| LLM invents steps or citations | Strict prompt, structured output, server-side checks of IDs and excerpts, failing steps dropped, gate downgrades the result |
| Confidence weights tuned on the test set | Tune on the validation split only. Report calibration on test |
| No API key, rate limits or network failure during the demo | Extractive fallback, cached example runs and a `LLM_ENABLED=false` mode |
| Python 3.14 wheel problems | Pin 3.12 with uv |
| Time overrun | Steps 1–7 already form a complete submission without the LLM. Steps 8–10 add value on top |

**Decisions for you**
1. Is the stack choice (Python, FastAPI + Streamlit) acceptable, or does the hackathon require something else, for example a React UI?
2. Do you have a provided or real dataset, or should we go synthetic first as planned?
3. Can you use the Claude API (key or `ant auth login`)? If not, Option A is the whole submission.
4. How long until the deadline? This decides whether steps 8–10 go in fully or trimmed.
