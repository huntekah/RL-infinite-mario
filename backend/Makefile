.PHONY: sync run check

sync:
	uv sync

run:
	uv run python -m uvicorn src.main:app --reload --port 8000

check:
	@command -v uv >/dev/null 2>&1 || (echo "Error: uv not found. Install with: curl -LsSf https://astral.sh/uv/install.sh | sh" && exit 1)
