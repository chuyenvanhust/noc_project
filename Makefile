.PHONY: data parse preprocess features split cv evaluate analyze figures docs test all
data:        ; python scripts/00_download_data.py
parse:       ; python scripts/01_parse_data.py
preprocess:  ; python scripts/02_preprocess.py
features:    ; python scripts/03_build_features.py
split:       ; python scripts/04_make_splits.py
cv:          ; python scripts/05_run_cv.py --protocol donor group random && \
	python scripts/05_run_cv.py --protocol donor group random --models majority mac_raw && \
	python scripts/05_run_cv.py --protocol group --models deepsets_allele deepsets_noheight deepsets_mean deepnoc_noaux && \
	python scripts/05_run_cv.py --protocol sets2 sets4 --models deepsets deepnoc rf
evaluate:    ; python scripts/06_evaluate.py
analyze:     ; python scripts/07_analyze.py && python scripts/07b_training_curves.py
figures:     ; python scripts/08_figures.py && python scripts/09_illustrations.py
docs:        ; python docs/generate_report_docx.py && python slide/generate_slides.py
test:        ; python -m pytest -q tests
all: data parse preprocess features split cv evaluate analyze figures docs
