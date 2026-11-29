# QTEA-RAG

QTEA-RAG is a sample claim-verification application. It retrieves passages with
BM25 and Sentence-Transformers, fuses the rankings with reciprocal rank fusion,
and assesses each passage against the submitted claim with an MNLI model. Its
arbitration discounts out-of-period evidence, counts related reporting as one
source, compares support/contradiction/neutrality, and abstains when evidence or
confidence is inadequate.

The included corpus contains clearly labelled fictional sample passages and
example.org-style links. It is for demonstrating the workflow, not for making
real-world claims.

## Run locally

Use Python 3.11 or 3.12. Python 3.14 does not have a compatible
`torch==2.7.0` wheel, and `numpy<2` may need a source build there. The first run
downloads the dense retrieval and NLI model weights and may take several
minutes. The NLI model uses a CUDA GPU when available and otherwise runs on CPU.

Recent verification uses the free, keyless GDELT DOC API. When the claim
contains a year, the app also searches GDELT's historical Global Knowledge
Graph (GKG) through BigQuery and fetches the corresponding public article pages
for readable text. Historical searches therefore need a Google Cloud project
with BigQuery enabled and Application Default Credentials configured. BigQuery
may incur usage charges; each historical query has a default 10 GB bytes-billed
limit.

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export GDELT_BIGQUERY_PROJECT="your-google-cloud-project-id"
gcloud auth application-default login
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Confirm the version printed after activation is Python 3.12.x. On Debian/Ubuntu,
if `venv` or `ensurepip` is missing, install `python3.12-venv` first.
Before using historical search, enable the BigQuery API for the project and
ensure its billing setup is active. `GOOGLE_APPLICATION_CREDENTIALS` can point
to a service-account JSON file in hosted environments; never commit that file.
Recent GDELT DOC searches need no Google credentials.

Alternatively, put `GDELT_BIGQUERY_PROJECT=your-google-cloud-project-id` in
the repository-root `.env` file. Local ADC credentials are still required for
historical queries; the old `GNEWS_API_KEY` setting is no longer used.
If a year query exceeds the default scan cap, set `GDELT_MAX_BYTES_BILLED` to a
higher byte count only if you accept the corresponding BigQuery cost.

Open [http://localhost:8000](http://localhost:8000). API documentation is
available at [http://localhost:8000/docs](http://localhost:8000/docs).

## API

### Verify a claim

```bash
curl -X POST http://localhost:8000/api/verify \
  -H 'Content-Type: application/json' \
  -d '{"claim":"Kenya had one of the highest maternal mortality rates in 2023","top_k":8}'
```

Verification searches GDELT DOC's recent rolling window. If the claim contains
a year from 2015 onward, it also queries the historical GDELT GKG dataset in
BigQuery for that year, then attempts to fetch readable text from the source
article URLs. The response contains the decision (`Supported`, `Refuted`,
`Conflicting`, or `Insufficient`), confidence, abstention state, weighted
signal totals, the independent relevant-source count, and retrieved passages
with their NLI scores, temporal notes, and source-cluster labels. Cosine
relevance below `0.25` is shown in the results but excluded from the decision.
GDELT DOC covers a rolling three-month window; GKG archive records begin in
February 2015 and contain
article metadata, not article text. Historical search consequently needs
BigQuery credentials and accessible publisher pages. Inaccessible pages are
not treated as claim evidence. No results produce an `Insufficient` verdict.
Historical lookup is limited to three distinct years per claim.

`GET /health` reports whether historical BigQuery search is configured.
Year-specific verification returns HTTP 503 if the project or credentials are
missing and HTTP 502 for an upstream/API failure. `GET /api/corpus` and
`POST /api/corpus` remain available for managing the bundled sample corpus, but
those passages are not used for live verification.

### Inspect or add passages

```bash
curl http://localhost:8000/api/corpus

curl -X POST http://localhost:8000/api/corpus \
  -H 'Content-Type: application/json' \
  -d '{"passages":[{"publisher":"Example Desk","url":"https://news.example.org/story","date":"2024-01-20","text":"SAMPLE: Add a clearly sourced passage here.","original_source":"optional-source-key"}]}'
```

The add endpoint appends passages in memory and rebuilds both retrieval indexes.
An `id` is optional and generated when omitted. Provide `publisher`, `url`, and
`text`; `date` and `original_source` are optional. Restarting the process resets
runtime additions to `data/corpus.json`. The corpus file must be a JSON array
with the same passage fields.

Corpus additions rebuild the stored corpus index, but live verification
continues to use GDELT results only.

## Docker and Hugging Face Spaces

The Docker image uses CPU-only PyTorch and downloads both model snapshots during
the image build. It listens on `$PORT` when set and otherwise on port 7860, as
expected by Hugging Face Spaces' Docker SDK.

```bash
docker build -t qtea-rag .
export GDELT_BIGQUERY_PROJECT="your-google-cloud-project-id"
docker run --rm -p 7860:7860 \
  -e GDELT_BIGQUERY_PROJECT \
  -e GOOGLE_APPLICATION_CREDENTIALS=/run/secrets/google-credentials.json \
  -v "$HOME/google-credentials.json:/run/secrets/google-credentials.json:ro" \
  qtea-rag
```

For a GPU deployment, use an appropriate CUDA-enabled PyTorch environment
instead of the CPU image. Configure Google Application Default Credentials for
the runtime identity to enable historical queries. Recent DOC search works
without BigQuery setup; never bake credentials into the image.

## Optional Google Colab

These cells install dependencies, start the app, and create a public
Cloudflare Quick Tunnel URL (no tunnel account token is required). Runtime
additions to the sample corpus are not persisted when the Colab runtime stops.

```python
# Cell 1: check out the project, install dependencies, and get cloudflared.
!git clone https://github.com/SimiPrincy/QTEA.git /content/QTEA
%cd /content/QTEA
!pip -q install -r requirements.txt
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
!chmod +x /usr/local/bin/cloudflared
```

```python
# Cell 2: authenticate to Google Cloud for historical BigQuery searches.
import os
from google.colab import auth

auth.authenticate_user()
os.environ["GDELT_BIGQUERY_PROJECT"] = input("Google Cloud project ID: ").strip()
```

```python
# Cell 3: launch FastAPI in the background. First model downloads can take time.
import subprocess
import time
import urllib.request

app_log = open("/tmp/qtea-rag.log", "w")
app_process = subprocess.Popen(
    ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"],
    stdout=app_log,
    stderr=subprocess.STDOUT,
)
for _ in range(120):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2):
            print("QTEA-RAG is ready on port 8000.")
            break
    except Exception:
        if app_process.poll() is not None:
            raise RuntimeError("The app stopped during startup; inspect /tmp/qtea-rag.log.")
        time.sleep(5)
else:
    raise TimeoutError("The app did not become ready; inspect app_process output.")
```

```python
# Cell 4: start the public quick tunnel and print its URL.
import re
import subprocess
import time

tunnel_process = subprocess.Popen(
    ["cloudflared", "tunnel", "--url", "http://localhost:8000"],
    stdout=open("/tmp/qtea-tunnel.log", "w"),
    stderr=subprocess.STDOUT,
)
public_url = None
for _ in range(60):
    with open("/tmp/qtea-tunnel.log") as tunnel_log:
        log_text = tunnel_log.read()
    match = re.search(r"https://[-a-zA-Z0-9.]+\.trycloudflare\.com", log_text)
    if match:
        public_url = match.group(0)
        break
    time.sleep(1)
if not public_url:
    raise RuntimeError("Could not find a tunnel URL; inspect /tmp/qtea-tunnel.log.")
print("Open:", public_url)
```

## Assumptions and limitations

- Recent retrieval uses the GDELT DOC API, which searches a rolling
  three-month period. Year-specific queries also use the historical GDELT GKG
  BigQuery dataset, available from February 2015 onward.
- Historical search requires a Google Cloud project and credentials. Queries
  are bounded to one claim year and capped at 10 GB processed by default;
  Google Cloud may charge for BigQuery usage.
- GKG stores article metadata rather than full text. The app attempts to fetch
  article pages and excludes historical entries when readable text is
  unavailable. Publisher sites may block access or remove older stories.
- `date` should be a year or date string containing the publication year.
- Same-domain, same-`original_source`/`id`, or near-duplicate passages are
  treated as one reporting cluster. The strongest relevant passage represents
  the cluster's single vote.
- A cosine similarity threshold of 0.25, two independent relevant sources, a
  0.30 conflict minority, and 0.60 minimum confidence are demonstration
  thresholds, not empirically calibrated production values.
- NLI probabilities and retrieval relevance are model signals, not guarantees
  of factual accuracy. Review evidence and improve the corpus before using the
  system for consequential verification.
- The application does not implement source graphs, trend analysis, or
  LLM-generated explanations.
