.PHONY: install data train test lint
PY ?= python
install:
	$(PY) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -r requirements.txt
data:
	bash scripts/download_data.sh data/plantvillage
train: data
	PYTHONPATH=src $(PY) -u -m leafnet.run --data data/plantvillage/raw/color --epochs 25
test:
	PYTHONPATH=src $(PY) -m pytest -q
lint:
	ruff check .
