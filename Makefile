.PHONY: test demo bench fault-replay serve

PYTHONPATH ?= src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m cathode_eff_batch.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m cathode_eff_batch.cli bench --items 1500 --batch-size 50

fault-replay:
	PYTHONPATH=$(PYTHONPATH) python3 -m cathode_eff_batch.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m cathode_eff_batch.cli serve --host 0.0.0.0 --port 8000
