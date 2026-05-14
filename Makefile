# FormFinder -- song-form discovery (Foote self-similarity method)
# Run `make` or `make help` to list targets.

PY := .venv/bin/python

.PHONY: help env test run forms doit clean distclean

help:
	@echo "Targets:"
	@echo "  env       - create the uv environment (.venv) and install deps"
	@echo "  test      - run the unit test suite"
	@echo "  run       - analyze ./data/raw/*.wav -> ./data/form/*.form"
	@echo "  forms     - print the discovered form of each .form file"
	@echo "  doit      - run the doit script (tests + analysis + summary)"
	@echo "  clean     - remove generated forms and __pycache__"
	@echo "  distclean - clean, and also remove the .env environment"

env:
	uv venv .venv
	VIRTUAL_ENV=.venv uv pip install -r requirements.txt

test: $(PY)
	$(PY) -m pytest tests/ -q

run: $(PY)
	$(PY) discover_form.py

forms:
	@for f in data/form/*.form; do \
		echo "--- $$f ---"; \
		grep -E '^# (file|letter_form|label_form):' "$$f"; \
	done

doit: $(PY)
	./doit

$(PY):
	$(MAKE) env

clean:
	rm -rf __pycache__ tests/__pycache__ .pytest_cache
	rm -f data/form/*.form

distclean: clean
	rm -rf .venv
