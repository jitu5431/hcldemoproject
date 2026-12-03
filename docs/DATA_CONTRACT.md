# Data contract (shared by generator, indexer, classifier, evaluation)

## Files (written by `data/generate/gen_synthetic.py`, seed 42, byte-identical on re-run)

### `data/processed/tickets.csv`
UTF-8, header row, columns exactly as the `tickets` table in `app/core/db.py`:

`ticket_id, title, description, symptoms, application, affected_service, environment, category, subcategory, priority, intent, status, assignment_group, created_at, resolved_at, resolution_notes, root_cause, kb_refs, cluster_id, sensitivity, split, is_synthetic, label_source, hard_case`

- `ticket_id`: `INC` + 6 digits (incident) or `REQ` + 6 digits (service request).
- `category`/`subcategory`/`priority`/`intent`/`application`/`environment`/`assignment_group`: values only from `app/core/taxonomy.yaml`. Out-of-scope tickets use the closest category, and their `cluster_id` is empty.
- `status`: `resolved | closed | open | in_progress`. Only resolved/closed rows have `resolution_notes`, `root_cause` and `resolved_at`.
- `created_at`/`resolved_at`: ISO-8601 `YYYY-MM-DDTHH:MM:SS`. The data's reference "now" is **2026-11-30T12:00:00**. Every date is on or before it.
- `kb_refs`: a JSON list string, e.g. `["KB-007"]` or `[]`.
- `cluster_id`: `C###`. Tickets sharing a root cause or fix share the same cluster. This is the gold label for duplicate/similar retrieval.
- `sensitivity`: `public | internal | restricted`.
- `split`:
  - `history` is the searchable corpus.
  - `val` and `test` are query tickets with gold labels. They are not indexed for retrieval.
- `hard_case`: empty, or one of `decoy | vague | conflicting | out_of_scope | near_priority`. It is set on val/test rows, and on history rows where relevant.
- `is_synthetic=1`, `label_source=generated` on every row.

### `data/processed/kb.jsonl`
One JSON object per line with the keys `kb_id, title, body, application, category, subcategory, approved, sensitivity, is_synthetic`. The `kb_id` format is `KB-###`.

## Gold labels for evaluation
- **Retrieval relevance:** a query ticket q is relevant to a history ticket h when `h.cluster_id == q.cluster_id` and q's cluster_id is not empty.
- **Decoy:** a history ticket from a *different* cluster that shares surface keywords with q. Decoy rate = the share of queries where such a ticket ranks above the first relevant one.
- **Classification:** the `category`, `subcategory`, `priority` and `intent` columns.
