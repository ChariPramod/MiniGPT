.PHONY: setup train sample test format clean help

# Default target
help:
	@echo "Available targets:"
	@echo "  setup   - Create virtual environment and install dependencies"
	@echo "  train   - Train the model with default settings"
	@echo "  sample  - Generate text sample from best checkpoint"
	@echo "  test    - Run all tests"
	@echo "  format  - Format code with ruff (if available)"
	@echo "  clean   - Clean up generated files"

setup:
	python -m venv .venv
	@echo "Virtual environment created. Activate with:"
	@echo "  source .venv/bin/activate  (Linux/Mac)"
	@echo "  .venv\\Scripts\\activate     (Windows)"
	@echo "Then run: pip install -r requirements.txt"

train:
	python -m src.train

sample:
	python -m src.generate --ckpt_path checkpoints/best.ckpt --tokens 400

test:
	pytest -q

format:
	@command -v ruff >/dev/null 2>&1 && ruff format . || echo "ruff not installed, skipping format"
	@command -v ruff >/dev/null 2>&1 && ruff check --fix . || echo "ruff not installed, skipping check"

clean:
	rm -rf __pycache__ src/__pycache__ tests/__pycache__
	rm -rf .pytest_cache
	rm -rf checkpoints/*.ckpt checkpoints/*.pt
	find . -name "*.pyc" -delete