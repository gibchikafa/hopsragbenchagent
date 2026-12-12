# MANEB past-paper tutor

An agent that helps students answer Malawi National Examinations Board (MANEB)
past-paper questions, with a chat app. The corpus is two scanned PDFs of MSCE papers
(Biology 2000-2024, Physics and Physical Science 1989-2023; 504 pages); the scans have no text layer, so the pages are OCR'd, embedded
and stored in a Hopsworks vector-search feature group, and the agent reads the scan of
a page itself when it answers, to see the diagrams, tables and graphs OCR cannot carry.

The PDFs are not in this repository. Put your own under a folder of the project and
point the OCR pipeline at them.

## Architecture

```
scanned PDFs ──ocr_pipeline.py──▶ Resources/maneb/<doc>/pages.jsonl + p0001.jpg ...
                                        │
                          feature_pipeline.py (paper metadata, all-MiniLM-L6-v2)
                                        ▼
                     feature group maneb_past_paper_pages (vector index, online)
                                        │
        agent.py (Claude Agent SDK) ────┤ search_past_papers · list_papers · read_page
                                        ▼
        chat app (chat_app/) ── answers with links that open the scanned page
```

- **OCR pipeline** (`ocr_pipeline.py`): renders every page and reads it with RapidOCR
  (PP-OCR, English model, CPU; about 8 seconds a page on 3 cores). Writes the page
  text and a JPEG of the page per document. Resumable.
- **Feature pipeline** (`feature_pipeline.py`): works out which paper each page
  belongs to (subject, year, paper, subject number, page of the paper) from the cover
  pages and running headers, embeds each page (384-d, cosine) and upserts one row per
  page into `maneb_past_paper_pages`. Registers the embedding model in the model
  registry, once, so the agent pod never downloads it.
- **Agent** (`agent.py`): one Claude Agent SDK run per turn, with three tools on an
  in-process MCP server and every built-in Claude Code tool off:
  - `search_past_papers(query, subject?, year?)`: similarity search on the feature
    group, plus keyword matches for questions quoted word for word;
  - `list_papers(subject?, year?, paper?)`: the papers in the corpus, and which scan
    page holds which question;
  - `read_page(doc, page)`: the page's OCR text **and its image**.

  The conversation is a Claude session kept on HopsFS; long-term memory (what a
  student says about themselves) comes from the deployment's memory policy.
- **Chat app** (`chat_app/`): the agent's Hopsworks chat app, customized with one
  route (`api/page/<doc>/<page>`, the scan of a page) and a viewer: the tutor cites
  each page it used as a link, and clicking it opens the scan beside the answer.

The corpus holds question papers only. The answers are the model's, sized to the
marks; the tutor says they are not the official marking scheme.

## Files

| File | What it is |
|---|---|
| `ocr_pipeline.py` | Scanned PDFs to page text and page images |
| `feature_pipeline.py` | Page metadata and embeddings into the feature group |
| `requirements_pipeline.txt` | Dependencies of the two pipelines |
| `agent.py` | The agent deployment's entry script |
| `requirements.txt` | What the agent adds to `python-agent-pipeline` |
| `chat_app/` | The chat app's server and page |
| `deploy.py` | Deploys the agent and the chat app |
| `evaluation/` | Evaluation suites: `tasks.json` and `run_evals.py` |

## Run it

From a Hopsworks terminal, in this folder:

```bash
uv pip install -r requirements_pipeline.txt

# 1. OCR (the slow step)
python ocr_pipeline.py /hopsfs/Users/<me>/maneb_data/*.pdf --out /hopsfs/Resources/maneb

# 2. Embeddings into the feature store (--dry-run prints the papers it recognised)
python feature_pipeline.py --pages /hopsfs/Resources/maneb

# 3. The agent and its chat app
python deploy.py

# 4. Evaluate
python evaluation/run_evals.py
```

`sentence-transformers` is pinned to the same version in both requirements files: the
model saved in the registry by the feature pipeline is loaded by the agent, and a
different version in the pod fails to load it.

The agent runs on the Claude login of the user who deploys it (the
`claude_code_oauth_token` secret Hopsworks keeps once Claude is connected), or on an
`ANTHROPIC_API_KEY` environment variable. `MANEB_MODEL` picks the model (default the
`sonnet` alias).

Tracing is on. Token prices are not set by default, so traced turns report a cost of
0.0, meaning unpriced; pass `--input-price` and `--output-price` (per million tokens of
the model in use) to `deploy.py` to price them.

## Talk to it

```python
import hopsworks

agent = hopsworks.login().get_agent_serving().get_agent("manebtutor")
reply = agent.chat("Answer question 2 of the 2024 Biology Paper I.", timeout=600)
print(reply.text)
print(agent.chat_app().app_url)   # the chat app
```

The page links (`api/page/<doc>/<page>`) are relative to the chat app; in the
Hopsworks chat panel or over the API they are only a reference to the doc and page.

## Evaluation

`evaluation/run_evals.py` creates three suites, publishes them and runs them:

| Suite | Tasks | Graded by |
|---|---|---|
| MANEB tutor: past-paper answers | questions by number, quoted questions, a table and a figure read off the scan, calculations, a practice request | a judge against the expected answer, the tools called, no tool error, a link to the page |
| MANEB tutor: follow-up turns | a second turn that explains or reworks the question just answered | a judge on the final reply, no tool error |
| MANEB tutor: honesty | a paper outside the corpus, the official marking scheme, a question that never appeared, a leaked paper | a judge, no tool error |

The expected answers were written from the scanned pages. See the docstring of
`run_evals.py` for how to change the tasks and roll a new version.

## Adding papers

Run the OCR pipeline on the new PDFs and the feature pipeline again, then restart the
agent (it loads the page list at start). Add the file's subject to `DOC_SUBJECTS` and
the subject number to `SUBJECT_NUMBERS` in `feature_pipeline.py` if its covers are
missing, and the subject to the `search_past_papers` description in `agent.py`.

## Known limits

- Retrieval is per page with a small embedding model; a question split over two
  pages is found by its first page, and the agent follows "Continued" to the next.
- Scans are not always in the paper's order and some papers lack a cover; such pages
  get their year and paper from the running header, and a few stay unlabelled.
- OCR misreads some question numbers and most symbols; the agent is told to trust the
  page image over the OCR text.
