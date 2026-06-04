PYTHON ?= python3
CONFIG ?= configs/config.yaml

.PHONY: help \
	labels parse-labels \
	candidates dr3-candidates \
	match rare-match \
	background \
	download-cutouts download-cutouts-overwrite \
	render-cutouts render-cutouts-overwrite \
	manifest training-manifest \
	tabular embeddings image hybrid \
	sweep rank \
	candidate-cutouts \
	dr2-train dr3-score dr3-review-set ingest-review validate-research research-package \
	preprocess cutouts train infer all \
	clean-reports clean-interim

help:
	@echo "Rare radio morphology pipeline"
	@echo ""
	@echo "Single-stage targets:"
	@echo "  make labels                    Parse rare label files"
	@echo "  make candidates                Filter LoTSS DR3 extended candidates"
	@echo "  make match                     Match rare labels to DR3 candidates"
	@echo "  make background                Build background/non-target examples"
	@echo "  make download-cutouts          Download and validate FITS cutouts"
	@echo "  make download-cutouts-overwrite Redownload FITS cutouts"
	@echo "  make render-cutouts            Render model/HD/preview PNGs"
	@echo "  make render-cutouts-overwrite  Rerender PNGs"
	@echo "  make manifest                  Build final training manifest"
	@echo "  make tabular                   Train tabular baseline"
	@echo "  make embeddings                Extract image embeddings from model PNGs"
	@echo "  make image                     Train image-embedding baseline"
	@echo "  make hybrid                    Train hybrid image+tabular classifier"
	@echo "  make sweep                     Score DR3 candidates"
	@echo "  make rank                      Rank top rare-candidate outputs"
	@echo "  make candidate-cutouts         Download/render ranked DR3 candidate cutouts"
	@echo "  make dr2-train                 Rebuild DR2 rare / DR3 background training artifacts and retrain"
	@echo "  make dr3-score                 Score the full DR3 candidate pool"
	@echo "  make dr3-review-set            Rank weighted DR3 review candidates and build review package"
	@echo "  make ingest-review             Ingest completed human review CSV"
	@echo "  make validate-research         Check release policy and review package artifacts"
	@echo "  make research-package          dr2-train -> dr3-score -> dr3-review-set -> validate-research"
	@echo ""
	@echo "Grouped targets:"
	@echo "  make preprocess                labels -> candidates -> match -> background"
	@echo "  make cutouts                   download-cutouts -> render-cutouts -> manifest"
	@echo "  make train                     tabular -> embeddings -> image -> hybrid"
	@echo "  make infer                     sweep -> rank"
	@echo "  make all                       preprocess -> cutouts -> train -> infer"
	@echo ""
	@echo "Variables:"
	@echo "  PYTHON=$(PYTHON)"
	@echo "  CONFIG=$(CONFIG)"

labels: parse-labels

parse-labels:
	$(PYTHON) -m src.labels.build_rare_label_store --config $(CONFIG)

candidates: dr3-candidates

dr3-candidates:
	$(PYTHON) -m src.catalog.build_candidates --config $(CONFIG)

match: rare-match

rare-match:
	$(PYTHON) -m src.matching.match_rare_to_dr3 --config $(CONFIG)

background:
	$(PYTHON) -m src.training.build_background_set --config $(CONFIG)

download-cutouts:
	$(PYTHON) -m src.cutouts.download_cutouts --config $(CONFIG)

download-cutouts-overwrite:
	$(PYTHON) -m src.cutouts.download_cutouts --config $(CONFIG) --overwrite

render-cutouts:
	$(PYTHON) -m src.cutouts.render_png --config $(CONFIG)

render-cutouts-overwrite:
	$(PYTHON) -m src.cutouts.render_png --config $(CONFIG) --overwrite

manifest: training-manifest

training-manifest:
	$(PYTHON) -m src.training.build_training_manifest --config $(CONFIG)

tabular:
	$(PYTHON) -m src.training.train_tabular_baseline --config $(CONFIG)

embeddings:
	$(PYTHON) -m src.training.extract_image_embeddings --config $(CONFIG)

image:
	$(PYTHON) -m src.training.train_image_embedding_baseline --config $(CONFIG)

hybrid:
	$(PYTHON) -m src.training.train_hybrid_xgboost --config $(CONFIG)

sweep:
	$(PYTHON) -m src.inference.sweep_dr3 --config $(CONFIG)

rank:
	$(PYTHON) -m src.inference.rank_candidates --config $(CONFIG)

candidate-cutouts:
	$(PYTHON) -m src.inference.build_candidate_cutouts --config $(CONFIG)

dr2-train: preprocess download-cutouts-overwrite render-cutouts-overwrite manifest train

dr3-score: sweep

dr3-review-set: rank candidate-cutouts

ingest-review:
	$(PYTHON) -m src.review.ingest_review --config $(CONFIG)

validate-research:
	$(PYTHON) -m src.validation.research_product_checks --config $(CONFIG)

research-package: dr2-train dr3-score dr3-review-set validate-research

preprocess: labels candidates match background

cutouts: download-cutouts render-cutouts manifest

train: tabular embeddings image hybrid

infer: sweep rank

all: preprocess cutouts train infer

clean-reports:
	find reports -type f ! -name ".gitkeep" -delete

clean-interim:
	find data/interim -type f ! -name ".gitkeep" -delete
