.DEFAULT_GOAL := help

export DEV_UID := $(shell id -u)
export DEV_GID := $(shell id -g)

.PHONY: help build shell format lint typecheck test verify

help:
	@printf '%s\n' \
		'make help       List available targets' \
		'make build      Build the development image' \
		'make shell      Open a Bash shell in the development container' \
		'make format     Apply Ruff formatting to source and tests' \
		'make lint       Check source and tests with Ruff' \
		'make typecheck  Run Pyright' \
		'make test       Run pytest' \
		'make verify     Check formatting, lint, types, and tests'

build:
	docker compose build dev

shell:
	docker compose run --rm dev bash

ifeq ($(P0_CONTAINER),1)
format:
	ruff format .

lint:
	ruff check .

typecheck:
	pyright --pythonpath "$(UV_PROJECT_ENVIRONMENT)/bin/python"

test:
	pytest

verify:
	ruff format --check .
	$(MAKE) lint
	$(MAKE) typecheck
	$(MAKE) test
else
format lint typecheck test verify:
	docker compose run --rm -T dev make $@
endif
