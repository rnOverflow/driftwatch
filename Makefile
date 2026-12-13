export HF_HOME := $(CURDIR)/.hf
export UV_CACHE_DIR := $(CURDIR)/.uv-cache

.PHONY: test spike calibrate report up

test:
	uv run pytest -v

spike:
	uv run python -m scripts.spike

calibrate:
	uv run python -m scripts.calibrate

report:
	uv run python -m scripts.report

up:
	uv run uvicorn driftwatch.main:app --host 127.0.0.1 --port 8001 --timeout-graceful-shutdown 1
