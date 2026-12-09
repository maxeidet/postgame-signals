#!/usr/bin/env bash
# Reproduce the whole pipeline.
#
#   ./run_all.sh data    scrape (cached) -> parse -> results -> speaker linking -> masking -> documents
#   ./run_all.sh gpu     embeddings, fine-tuned BERT, zero-shot LLM   (run on the LiU GPU machine)
#   ./run_all.sh models  RQ1 classical models, RQ2 prediction, RQ3 topics (after "gpu" for embeddings)
#   ./run_all.sh smoke   classical models on small subsets (laptop: downloads no models)
#   ./run_all.sh gpu_smoke  model scripts on small subsets (GPU machine, before "gpu")
#   ./run_all.sh all     data + gpu + models
#
# Every step caches its output, so re-running continues where it stopped.
set -euo pipefail
cd "$(dirname "$0")"
PY="uv run python"

data() {
  $PY src/crawl_asap.py download --offline
  $PY src/parse_transcripts.py
  $PY src/fetch_results.py
  $PY src/link_speakers.py
  $PY src/mask_entities.py
  $PY src/build_docs.py
}

gpu() {
  $PY src/represent.py
  $PY src/bert_classify.py --task rq1
  $PY src/bert_classify.py --task rq2 --texts text_ner
  $PY src/llm_classify.py
}

models() {
  $PY src/classify.py
  $PY src/predict_future.py
  $PY src/topics.py
}

smoke() {
  $PY src/classify.py --limit 300 --texts text_ner
  $PY src/predict_future.py --limit 120 --texts text_ner
  $PY src/topics.py --k 8 --limit 300
}

# Quick check of the model scripts on the GPU machine before the full "gpu" run.
gpu_smoke() {
  $PY src/represent.py --docs rq1 --texts text_ner --limit 40
  $PY src/bert_classify.py --task rq1 --limit 60 --epochs 1 --seeds 0 --texts text_ner
  $PY src/llm_classify.py --limit 10 --texts text_ner
}

case "${1:-all}" in
  data) data ;;
  gpu) gpu ;;
  models) models ;;
  smoke) smoke ;;
  gpu_smoke) gpu_smoke ;;
  all) data; gpu; models ;;
  *) echo "usage: $0 {data|gpu|models|smoke|gpu_smoke|all}"; exit 1 ;;
esac
