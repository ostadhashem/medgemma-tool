SHELL := /bin/bash
VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

export LOAD_4BIT ?= 0
export HF_HOME ?= $(HOME)/.cache/huggingface

.PHONY: venv install smoke run

venv:
	python3 -m venv $(VENV)
	@echo "Run: source $(VENV)/bin/activate"

install:
	$(PIP) install --upgrade pip
	# Install torch separately as per your CUDA version (see README)
	$(PIP) install -r requirements.txt

smoke:
	mkdir -p data/images artifacts/answer
	# If no image present, create a tiny placeholder note (user should drop a real image)
	[ -f data/images/sample.jpg ] || echo "Put a sample .jpg or .png into data/images/ as sample.jpg" > data/images/README.txt
	$(PY) -m src.graph.medgemma_run --question "Summarize pathology findings from these patches." --image-folder data/images --out artifacts/answer/medgemma_smoke.json --k 3
	@echo "Smoke wrote artifacts/answer/medgemma_smoke.json"

run:
	$(PY) -m src.graph.medgemma_run --question "$$QUESTION" --image-folder "$$IMAGEFOLDER" --out artifacts/answer/out.json --k 3
