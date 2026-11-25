.PHONY: help install run ingest index eval test clean

PY := .venv/Scripts/python.exe
ifeq ($(OS),)
PY := .venv/bin/python
endif

help:
	@echo "install  create venv and install dependencies"
	@echo "run      start the web app on http://127.0.0.1:5000"
	@echo "ingest   videos -> mp3 -> json -> embeddings (full rebuild)"
	@echo "index    re-embed existing data/jsons (no Whisper needed)"
	@echo "eval     retrieval quality: recall@k and MRR"
	@echo "test     live end-to-end smoke test"

install:
	python -m venv .venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements.txt
	@test -f .env || (cp .env.example .env && echo "created .env - add your LLM_API_KEY")

run:
	$(PY) run.py

ingest:
	$(PY) -m src.ingest.video_to_mp3
	$(PY) -m src.ingest.transcribe --task translate
	$(PY) -m src.ingest.build_index --window 30

index:
	$(PY) scripts/rebuild_index.py

eval:
	$(PY) scripts/eval_retrieval.py

test:
	$(PY) scripts/smoke_test.py

clean:
	rm -rf __pycache__ src/__pycache__ src/ingest/__pycache__ scripts/__pycache__ logs/*.log
