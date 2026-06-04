# Rare Radio Morphology Discovery Pipeline

This project builds a reproducible discovery package for rare radio morphologies in LoTSS.

## Data Policy

- Rare training examples use DR2 cutout images.
- Background training examples use DR3 extended non-target sources.
- Discovery candidates are scored from the DR3 catalog.
- Bent-tail labels from `final_table3_bt.txt` are modeled as `NAT` and `WAT`; their FR morphology is preserved in `subtype_label`.
- Human-reviewed DR3 candidates are ingested into the next training cycle:
  - accepted rows become verified DR3 rare examples
  - rejected rows become hard-background negatives
  - uncertain rows are retained in reports but excluded from retraining

## Background Sampling

Background examples are sampled from filtered LoTSS DR3 extended candidates. Sources within 30 arcsec of known rare labels are excluded. The target count is:

```text
background_count = min(5 * rare_count, max_background)
```

Sampling is stratified over quantile bins of `major_axis` and `Total_flux` so the background set is not trivially separable from the rare-source size/flux distribution.

## Main Commands

```bash
make dr2-train
make dr3-score
make dr3-review-set
make validate-research
```

`make research-package` runs those targets in sequence.

Use `make ingest-review` after the completed human review CSV has been written to the configured `inference.review_input_csv` path.

## Review Package

The weighted DR3 review set is selected from all scored DR3 candidates with:

```text
family_review_score = p_rare * p_<family>
```

The review set contains 1,000 rows with family quotas biased toward lower-recall classes, bounded by the configured minimum and maximum per family. Candidate cutout generation writes:

- weighted review catalog
- human review CSV template
- per-family contact sheets
- FITS, model PNG, HD PNG, and preview PNG paths
- download/render manifests

## Key Outputs

- `data/processed/rare_training_manifest.parquet`
- `models/*.pkl` and `models/*.metadata.json`
- `reports/candidate_rankings/dr3_scored_candidates.parquet`
- `reports/candidate_rankings/dr3_rare_candidates.csv`
- `reports/candidate_rankings/dr3_human_review_template.csv`
- `reports/contact_sheets/dr3_weighted_review/`
- `reports/candidate_rankings/dr3_human_review_ingestion_summary.csv`

## Validation

`make validate-research` checks that rare training rows use DR2, background rows use DR3, the weighted review set has the configured size and quota bounds, source IDs are unique, and review PNGs are readable.
