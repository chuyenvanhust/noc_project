.PHONY: data parse preprocess features split cv sota evaluate analyze figures docs test all
data:        ; python scripts/00_download_data.py
parse:       ; python scripts/01_parse_data.py
preprocess:  ; python scripts/02_preprocess.py
features:    ; python scripts/03_build_features.py
split:       ; python scripts/04_make_splits.py
cv:          ; python scripts/05_run_cv.py --protocol donor group random && \
	python scripts/05_run_cv.py --protocol donor group random --models majority mac_raw && \
	python scripts/05_run_cv.py --protocol group --models deepsets_allele deepsets_noheight deepsets_mean deepnoc_noaux && \
	python scripts/05_run_cv.py --protocol sets2 sets4 --models deepsets deepnoc rf
sota:        ; python scripts/05b_pretrain_deepnoc.py && \
	python scripts/05_run_cv.py --protocol donor --models tree && \
	python scripts/05c_tawseem_goc.py --protocol paper && python scripts/05c_tawseem_goc.py --protocol donor && \
	python scripts/05d_deepnoc_goc.py --protocol pretrained && python scripts/05d_deepnoc_goc.py --protocol paper && \
	python scripts/05d_deepnoc_goc.py --protocol donor && \
	python scripts/05e_paper_split.py --models mac lda rf cnn1d tawseem deepnoc deepsets tree && python scripts/06b_sota_compare.py
evaluate:    ; python scripts/06_evaluate.py
analyze:     ; python scripts/07_analyze.py && python scripts/07b_training_curves.py
figures:     ; python scripts/08_figures.py && python scripts/09_illustrations.py
docs:        ; python docs/generate_report_docx.py && python slide/generate_slides.py
test:        ; python -m pytest -q tests
all: data parse preprocess features split cv sota evaluate analyze figures docs
