export HF_HOME := $(CURDIR)/.hf
export UV_CACHE_DIR := $(CURDIR)/.uv-cache

.PHONY: test spike

test:
	uv run pytest -v

spike:
	uv run python -m scripts.spike
