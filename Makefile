.PHONY: install test lint smoke clean

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

smoke:
	python -c "from syncnet_lite import Config, SyncNetLite; from syncnet_lite.utils import parameter_report; m = SyncNetLite(Config()); print(parameter_report(m))"

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache **/__pycache__
