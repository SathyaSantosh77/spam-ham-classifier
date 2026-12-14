.PHONY: install test lint train

install:
	pip install -r requirements.txt pytest ruff

test:
	pytest -q

lint:
	ruff check .

train:
	python train.py --output spam-ham-classifier
