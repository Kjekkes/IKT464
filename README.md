# AI-assisted customer intelligence from Salesforce reports

Code for the IKT464 project *AI-Assisted Customer Intelligence: Extracting Risks and
Trends from Internal Salesforce Reports* (University of Agder, 2026). For one customer at
a time, the prototype gives a language model the customer's visit reports and cases in
date order and returns risks, opportunities, and trends, each with its development over
time, and a product-value status (strengthening, stable, weakening, or unclear). Every
conclusion cites the reports it is based on.

The repository contains code only. No customer data, model output, review files, or
results are included, and the scripts need an export of Elkem's processed Salesforce
reports to run.

## Setup

    pip install -r requirements.txt
    copy .env.example .env      (then fill in the Azure OpenAI endpoint, key and deployments)

## Main files

| File | Purpose |
|---|---|
| `customer_report.py` | Loads exported report passages, rebuilds reports and groups them by customer; original single-customer dashboard |
| `llm_analysis.py` | Prompt, output schema, input formatting, and the Azure OpenAI call |
| `customer_dashboard.py` | Dashboard for business users built from stored results (`--demo` uses fictional data) |
| `sample_customers.py` | Selects and freezes the evaluation customers; writes reading views and review templates |
| `run_evaluation.py` | Runs customers x models x input representations x repeats |
| `baseline.py` | Rule-based baseline on the existing tags and sentiment |
| `score_runs.py`, `subgroup_scores.py` | Scores the runs against the manual reference |
| `annotation_status.py`, `freeze_reference.py`, `second_reviewer.py`, `annotator_agreement.py` | Manual review checks, freezing, and the second review round |
| `support_usage.py` | Technical-support usage measure |
| `eval_dashboard.py` | Dashboard of all runs and scores |
| `export_index.py`, `merge_pages.py` | Export of the processed reports from Azure AI Search |

## Files that are not included

- **Data and results:** report exports, model output, review files, scores, and dashboards
  built from real data.
- **The review guideline** (`annotation_guideline.md`), an internal Elkem document.
  `sample_customers.py` needs it to write the review material.
- **`product_value_context.local.txt`:** the confidential description of Elkem's market
  position in rule 10 of the prompt. Without it, `llm_analysis.py` uses the public wording
  from Appendix A of the report, so the prompt differs from the one that was evaluated.
- **`excluded_customers.local.txt`:** names of development customers excluded from the
  evaluation sample.
