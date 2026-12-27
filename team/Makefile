PY := .venv/bin/python
CONFIG ?= A0
SUBSET ?= smoke3
JOBS ?= 4

.PHONY: install data image up down test pipetest check run

install:        ## Python packages, exact versions
	test -d .venv || python3.12 -m venv .venv || python3.11 -m venv .venv
	$(PY) -m pip install -q -r requirements.lock.txt

data:           ## 3.4 GB: Subtask 3 training questions and the 25 smaller databases
	bash scripts/download_data.sh

image:          ## IBM's tool server, built from their Dockerfile
	cd .. && docker build -t benchmark_environ -f docker/Dockerfile.unified .

up:             ## start the tool server (Subtask 3 only) and wait until it answers
	docker compose up -d
	bash scripts/wait_ready.sh

down:
	docker compose down

test:           ## quick checks, no Docker or keys
	$(PY) -m pytest -q

pipetest:       ## the whole pipeline with a fake model: no keys, no cost
	$(PY) -m t11.run --config pipetest --subset $(SUBSET) --jobs $(JOBS)

check:          ## about ten tiny requests: does this provider work properly? Do this before a first run
	$(PY) -m t11.run.check_provider --config $(CONFIG)

run:            ## make run CONFIG=A0 SUBSET=dev50
	$(PY) -m t11.run --config $(CONFIG) --subset $(SUBSET) --jobs $(JOBS)
