.PHONY: all test lightgbm univariate figures clean

all: test lightgbm univariate figures

test:
	uv run pytest -q

lightgbm:
	uv run python scripts/03_fit_lightgbm.py

univariate:
	uv run python scripts/05_univariate_tests.py

figures:
	uv run python scripts/06_make_figures.py

clean:
	rm -rf .pytest_cache __pycache__ src/*/__pycache__ src/*/*/__pycache__
