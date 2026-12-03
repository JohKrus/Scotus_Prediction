# OT2026 predictions

Predictions for every October Term 2026 case argued or scheduled for argument through the
December 2026 sitting (22 cases), from four models, two replicates each, using the
`agentic_v2` deliberation pipeline in `code/scotus_v2`.

| Model label (`llm_model`) | API model ID |
|---|---|
| Claude-Opus-5.5 | `claude-opus-5-5` |
| Claude-Sonnet-5.5 | `claude-sonnet-5-5` |
| GPT-6.2-Astra | `gpt-6.2-astra` (reasoning effort: medium) |
| Gemini-4-Argon | `gemini-4-argon` (temperature 1.0) |

Retrieval embeddings: OpenAI `text-embedding-3-large` (unchanged from earlier terms).
Claude 5.5 and GPT-6.2 do not accept a custom temperature with reasoning enabled, so provider
defaults apply (earlier terms used 0.3 with GPT-5.2 / Claude Sonnet 4.6).

## Timing: before vs. after argument

Each prediction file records `generated_at_utc`, `argument_date` and `argued_at_generation`.
Git commit dates show when files were published, not when they were generated.

| Group | Cases | Generated | Relative to argument |
|---|---|---|---|
| December sitting | 25-238, 25-566, 25-840, 25-1017, 25-965, 26-426 | Dec 2-3, 2026 | **before** argument |
| Argued Oct 5 - Dec 1 | 25-170, 25-735, 25-498, 25-579, 25-5343, 25-459, 25-5930, 25-352, 25-581, 25-1003, 25-417, 25-159, 25-966, 25-183, 25-842, 25-246 | Dec 2, 2026 | after argument, before decision |

`sept2026_gpt52/` holds GPT-5.2 predictions for the six October-sitting cases, generated
2026-09-24 (before argument), copied unmodified.

## Inputs

* Docket filings from supremecourt.gov dated **on or before the argument date**.
* **No oral-argument transcripts.** None were present on the dockets, and the runner excludes
  transcripts and post-argument filings by rule (`has_transcripts: false` in every file).
* `inputs/<docket>_manifest.json` lists every input file with its filing date, URL and SHA-256.
  `input_manifest_sha256` in each prediction ties it to that list.
* 25-566 (Grant v. Higgins) is consolidated with 25-238; its inputs include the lead docket's filings.

## Files

* `<docket>_<model>_predictions.json` - two replicates (list of dicts).
* `<docket>_<model>_usage.json` - tokens and estimated USD cost. `model_cost_usd` covers the
  prediction model; `embedding_cost_usd` covers OpenAI embeddings. For results generated before
  2026-12-03 the embedding figure is an estimate from request counts in the run log (stated in
  `embedding_cost_basis`, roughly +/-20%); later runs count tokens exactly.
* `superseded/` - an earlier Gemini-4-Argon result for 25-1017, replaced by a re-run on
  2026-12-03 (see below). Kept for the record.
* `case_list.json` - the case list used for the latest run.

## Data-quality flags

When a model's reply cannot be parsed, the pipeline substitutes a default initial vote for that
justice (long-standing pipeline behaviour; `reasoning: "Fallback"`). Newer files record the count
per replicate in `parse_fallback_votes`. Results with any such votes (replicate 1, replicate 2):

* **25-1017 Gemini-4-Argon: (4, 5)** - re-run gave (4, 5) after the original (5, 5); treat as unreliable.
* 25-566 Gemini-4-Argon: (2, 3)
* 25-238 Claude-Opus-5.5: (0, 2); 25-170 Claude-Opus-5.5: (1, 2); 25-840 Claude-Opus-5.5: (0, 2);
  25-966 Claude-Opus-5.5: (2, 0); 25-1017 Claude-Opus-5.5: (1, 1)
* One default vote in one replicate: Claude-Opus-5.5 on 25-159, 25-183, 25-352, 25-5343, 25-735,
  25-965, 26-426; Gemini-4-Argon on 25-498.
* 25-566 GPT-6.2-Astra replicate 2: one initial vote defaulted after an "Event loop is closed"
  error (a technical failure, fixed for all later runs by running each model in its own process).

All other results have none.

## Pipeline changes for this run (all in this commit)

* `code/run_ot2026.py` - OT2026 runner (case list, scraping, before-argument input rule,
  per-model processes, discard-on-error guard, metadata, cost tracking).
* `code/scotus_v2/models.py`, `code/config.yaml` - opt-in registry for the four models above;
  existing runners and models unchanged.
* `code/scotus_v2/deliberation.py` - reads text from reasoning-model replies (content blocks).
* `code/scotus_v2/retrieval.py` - caches the FAISS index per document set. Previously every
  search re-embedded the whole case; results are unchanged, embedding cost drops ~90%.

Known issue in the shared scraper (`code/scraper_dockets.py`, not changed here): its skip filter
matches "distributed" anywhere, which drops every brief the docket marks "(Distributed)", and
"order" inside words like "Border". `run_ot2026.py` overrides the filter for OT2026. Earlier
terms' inputs may have been affected and are worth checking.
