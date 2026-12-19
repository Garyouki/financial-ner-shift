PY ?= python
ENC_SEEDS := 13 42 2026
GEN_SEEDS := 42 13 2026

all: data encoder generative analysis

data:
	$(PY) scripts/01_download_data.py
	$(PY) scripts/02_preprocess.py

predictions:
	$(PY) scripts/fetch_predictions.py

encoder:
	for s in $(ENC_SEEDS); do $(PY) scripts/03_train_encoder.py --seed $$s || exit 1; done
	$(PY) scripts/04_eval_encoder.py

generative:
	for s in $(GEN_SEEDS); do \
		$(PY) scripts/05_train_generative.py --seed $$s; \
		$(PY) scripts/06_eval_generative.py --seed $$s; \
	done

analysis:
	$(PY) scripts/07_analysis.py

.PHONY: all data predictions encoder generative analysis

audit:
	$(PY) audit.py
