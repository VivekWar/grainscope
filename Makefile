.PHONY: setup demo audit test benchmark view

setup:
	test -x .venv/bin/python || uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -r requirements.txt

demo: setup
	.venv/bin/python -m micro demo

audit:
	.venv/bin/python -m micro audit

test:
	.venv/bin/python -m pytest -q

benchmark:
	.venv/bin/python -m micro benchmark

view:
	.venv/bin/python -m http.server 8093 --bind 127.0.0.1 --directory runs/review
