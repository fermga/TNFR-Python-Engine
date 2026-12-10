.PHONY: help clean clean-caches disk-report test test-all examples docs docs-check all hello grammar sdk visualization lint format security security-audit security-setup dev-setup dev-test validate

help:
	@echo "TNFR development targets"
	@echo "  test        Run the routine engine/API test gate"
	@echo "  test-all    Include retained research suites (slow cases still opt-in)"
	@echo "  examples    Run the maintained introductory examples"
	@echo "  docs        Validate and build the documentation site"
	@echo "  docs-check  Run the fast documentation gate without building the site"
	@echo "  validate    Run documentation and SDK validation"
	@echo "  clean       Remove generated repository artifacts"
	@echo "  clean-caches  Also remove tool and source bytecode caches"
	@echo "  disk-report Summarize local disk usage without removing anything"
	@echo "  dev-setup   Install the supported minimal development extra"
	@echo "  security    Run dependency and source security checks"

clean:
	@python scripts/clean_repository.py

clean-caches:
	@python scripts/clean_repository.py --caches

disk-report:
	@python scripts/clean_repository.py --report

test:
	@python -m pytest

test-all:
	@python -m pytest tests

examples: hello grammar sdk

hello:
	@python examples/01_foundations/01_hello_world.py

grammar:
	@python examples/01_foundations/04_operator_sequences.py

sdk:
	@python examples/01_foundations/10_simplified_sdk_showcase.py

visualization:
	@python examples/08_emergent_geometry/179_phase_form_driven_response.py --output-dir output/phase_form_driven_response

docs-check:
	@python scripts/verify_internal_references.py --ci
	@python scripts/check_documentation.py

docs: docs-check
	@python scripts/prepare_docs.py
	@python -m mkdocs build --strict

lint:
	@python -m flake8 src --count --show-source --statistics

format:
	@python -m black src examples scripts

security security-audit:
	@python -m pip_audit
	@python -m bandit -r src -c bandit.yaml

security-setup:
	@python -m pip install -e ".[security]"

all: clean test examples docs

dev-setup:
	@python -m pip install -e ".[dev-minimal]"

dev-test:
	@python -m pytest --cov=src --cov-report=html

validate:
	@python -c "import tnfr; print('TNFR import: OK')"
	@python scripts/verify_internal_references.py --ci
	@python scripts/check_documentation.py
	@python -m pytest tests/sdk -q
