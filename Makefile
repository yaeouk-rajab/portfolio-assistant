.PHONY: install ingest ask serve eval test lint
install:
	pip install -e ".[dev]"
ingest:
	rag ingest data/docs
ask:
	rag ask "$(Q)"
serve:
	uvicorn ragshowcase.api:app --reload
eval:
	python evals/run_evals.py
test:
	pytest
lint:
	ruff check .
