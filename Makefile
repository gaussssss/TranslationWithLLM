.PHONY: help install dev test train translate notebook clean lint format

help:
	@echo "Transformer from Scratch - Available Commands"
	@echo "=============================================="
	@echo ""
	@echo "Setup & Installation:"
	@echo "  make install      - Install dependencies"
	@echo "  make dev          - Install with dev dependencies"
	@echo ""
	@echo "Development:"
	@echo "  make lint         - Run code linter (flake8)"
	@echo "  make format       - Format code with black"
	@echo "  make test         - Run unit tests"
	@echo ""
	@echo "Training & Running:"
	@echo "  make train        - Train translation model"
	@echo "  make translate    - Run translation example"
	@echo "  make notebook     - Launch Jupyter notebooks"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean        - Remove cache and temporary files"
	@echo ""

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements.txt
	pip install -e .[dev]

test:
	pytest tests/ -v

train:
	python -c "from src.tasks.translation_task_bpe import train_translation_model; \
	           model = train_translation_model(epochs=50, save_weights=True); \
	           print('✓ Training complete!')"

translate:
	python -c "from src.tasks.translation_task_bpe import translate, load_model; \
	           model = load_model(); \
	           text = 'bonjour comment allez vous'; \
	           result = translate(model, text); \
	           print(f'Input: {text}'); \
	           print(f'Output: {result}')"

notebook:
	jupyter notebook notebooks/

lint:
	flake8 src/ tests/ --max-line-length=100

format:
	black src/ tests/ --line-length=100
	isort src/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name ".DS_Store" -delete
	rm -rf .pytest_cache .coverage htmlcov dist build *.egg-info
	echo "✓ Cleanup complete"

.DEFAULT_GOAL := help
