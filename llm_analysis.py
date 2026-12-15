"""Live LLM analysis of a customer's chronological sequence of visit reports and cases.

Wires the Appendix A prompt from report.md into a real Azure OpenAI call.

Required environment variables:
    AZURE_OPENAI_ENDPOINT      e.g. "https://<resource>.cognitiveservices.azure.com/"
    AZURE_OPENAI_DEPLOYMENT    deployment name to call (e.g. "gpt-5.4-mini")
    AZURE_OPENAI_API_KEY       API key from the resource's Deployments + Endpoint page

Optional:
    AZURE_OPENAI_API_VERSION             default "2024-12-01-preview"
    AZURE_OPENAI_REASONING_EFFORT        only sent if set (e.g. "medium"),
                                          for reasoning-model deployments
    AZURE_OPENAI_PRICE_PER_1K_PROMPT     USD price per 1k prompt tokens, for
                                          estimated-cost reporting
    AZURE_OPENAI_PRICE_PER_1K_COMPLETION USD price per 1k completion tokens

Authentication uses a plain API key (no Entra ID / browser login). Keep
AZURE_OPENAI_API_KEY out of version control - it is a long-lived secret.
"""

import json
import os
import time
import re
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

SYSTEM_PROMPT_TEMPLATE = """You are performing customer-development analysis on a chronological
sequence of Salesforce visit reports and customer cases. Both are called
reports below; the TYPE line of each report says which it is.

Your task is to identify customer risks, opportunities, and meaningful
developments over time.

Rules:

1. Use only the information contained in the provided reports and metadata.
   Do not use external knowledge. Do not assume causes, intentions,
   commercial impact or customer attitudes that the reports do not support.

2. Treat the reports as a chronological sequence. Consider whether
   observations repeat, increase, decrease, remain stable, or contradict
   earlier observations. In these rules, a point in time is a half-year
   period (January-June or July-December); several reports from the same
   half-year count as one point in time.

3. Do not describe a development as increasing, decreasing, recurring,
   stable, or resolved unless the provided reports support that conclusion
   at two or more points in time. Several reports from the same half-year
   may strengthen the evidence, but they do not show development over time.

4. A single report may support a risk or opportunity if it explicitly
   contains such information, but do not infer a temporal trend from one
   observation alone. A finding supported at only one point in time can
   only be new or unclear.

5. Every finding must reference one or more report IDs from the provided
   input. Never invent a report ID, date, event, or customer fact.

6. If later reports contradict earlier reports, take the contradiction
   into account and include the conflicting reports as contradictory
   evidence.

7. Do not treat the absence of a tag or statement as evidence that the
   opposite is true.

8. Prefer a small number of well-supported findings over speculative or
   overlapping findings. Combine evidence that describes the same
   underlying commercial development into one finding, for example price
   complaints, the evaluation of a cheaper competitor and a later loss of
   volume to it. Create separate findings only for developments that could
   change independently. Do not create several findings because one
   development fits several categories; choose the category that best
   represents its main commercial meaning.

9. If the available information does not support a meaningful customer
   development, return no findings and set insufficient_evidence to true.
   Administrative records, such as contact or address changes, say nothing
   about the customer's development unless they contain other relevant
   information.

10. In addition to findings, always assess the stability of the customer's
    __PRODUCT_VALUE_CONTEXT__ Judge the trajectory across the
    reports, not any single report, and assess it after the findings.
    Status definitions:
    - weakening: evidence at two or more points in time that the customer's
      acceptance of Elkem's value proposition deteriorates, such as
      increasing price pushback, repeated or stronger requests for
      discounts, increasing interest in cheaper alternatives, competitor
      qualification or substitution, business lost to lower-priced or
      competing products, reduced purchases that the reports link to price,
      quality, service, supply reliability or competition, or quality or
      supply concerns that increasingly affect purchasing confidence or
      behaviour. Reduced volume that the reports attribute only to lower
      customer production, maintenance, normal demand variation or other
      causes unrelated to Elkem's value proposition is not weakening, and
      neither is an isolated complaint without an effect over time.
    - strengthening: evidence at two or more points in time of increasing
      acceptance of Elkem's value proposition, such as increasing acceptance
      of the price or premium, increasing appreciation of quality,
      reliability, technical value or service, increasing preference for
      Elkem over alternatives, or growing purchases or additional business
      that the reports link to Elkem's product or service value. Volume
      growth without evidence of why the customer buys more is not enough.
    - stable: evidence at two or more points in time positively indicates
      that the customer continues to accept Elkem's value proposition, such
      as stated preference, satisfaction, purchasing commitment or
      acceptance of the price, without meaningful deterioration or
      improvement. Routine orders and deliveries alone are not enough.
    - unclear: relevant evidence at fewer than two points in time,
      materially mixed evidence, purchasing changes that the reports do not
      link to Elkem's value proposition, mainly administrative or
      transactional reports, too little information about price, quality,
      competition, purchasing preference or value perception, or no
      reliable trajectory.
    Status must be one of: strengthening, stable, weakening, unclear.

11. Use strengthening, stable or weakening only if relevant evidence exists
    at two or more distinct points in time. Otherwise use unclear. Decide in
    this order: (a) if there is no evidence about the customer's acceptance
    of Elkem's price and value (price, quality, service, competition,
    substitution or purchasing preference) from at least two half-years,
    use unclear; (b) if the evidence shows a clear deterioration over time,
    use weakening; (c) if it shows a clear improvement over time, use
    strengthening; (d) if it positively indicates continued and
    substantially unchanged acceptance, use stable; (e) otherwise use
    unclear. Do not count positive and negative reports mechanically: strong
    technical satisfaction does not cancel evidence that the customer moves
    volume to a cheaper competitor. If the evidence supports materially
    different interpretations and no overall trajectory can be established,
    use unclear. When in doubt between stable and unclear, use unclear.
    The absence of complaints, competitor mentions or other tags is not
    evidence of stability.
    A TREND SUMMARY of tag counts per half-year period may be provided as
    a pre-computed aid; the report text is the primary evidence. The
    assessment must cite all report IDs that materially support the status,
    unless the status is unclear because there is no relevant evidence.

12. Fill in the finding fields as follows.
    finding_type: risk if the development could negatively affect the
    customer relationship, Elkem's competitive position, or existing or
    future business; opportunity if it could positively affect existing or
    future business; trend for a meaningful development that is neither.
    The reports must support the interpretation; a theoretical possibility
    is not enough.
    category, by the primary meaning of the finding:
    - market_intelligence: the customer's market, demand, production,
      industry conditions or commercial environment; general background is
      not a finding.
    - business_opportunity: a credible possibility of new or increased
      business, such as a new application, project, product qualification
      or expected increase in demand; routine enquiries and documentation
      requests are not enough.
    - complaint: the customer expresses dissatisfaction with a product,
      delivery, service, quality or another part of the relationship; a
      technical question without dissatisfaction is not a complaint.
    - competitor_intelligence: commercially relevant information about
      competitors or competing products, especially when it affects the
      customer's purchasing; a passing mention is not enough.
    - sales_loss: Elkem has lost or is losing identifiable business, volume
      or an order; a general decline in the customer's demand is not a
      sales loss unless Elkem's business was actually lost or displaced.
    - customer_technical_information: meaningful changes in the customer's
      technical requirements, production process, product use,
      qualification requirements or applications; routine technical
      support is not a finding.
    - sentiment: a meaningful change or persistent pattern in the
      customer's expressed attitude towards Elkem, its products or the
      relationship, clearly supported by the text; do not infer it from
      neutral wording, routine activity or the absence of complaints.
    development:
    - new: first appears at the most recent point in time in the customer's
      history, with no evidence of the same development earlier.
    - increasing / decreasing: present at two or more points in time and
      clearly more / less frequent, severe, concrete or commercially
      significant.
    - recurring: the same issue or development appears at two or more
      points in time without a clear increase or decrease.
    - stable: explicitly present at two or more points in time and
      substantially unchanged; not merely because nothing new was reported.
    - resolved: appears at an earlier point in time, and later evidence
      clearly shows that it was addressed, ended or no longer applies; not
      merely because later reports stop mentioning it.
    - unclear: relevant evidence that does not support a reliable
      conclusion about the development.
    When a clear direction exists, use increasing or decreasing rather than
    recurring.
    severity, by the commercial significance stated or clearly supported by
    the reports (choose the lower level when in doubt):
    - low: a relevant signal, concern or opportunity without a concrete
      commercial consequence or action.
    - medium: a concrete customer action, credible threat or credible
      opportunity, without material business impact yet.
    - high: actual or explicitly imminent material commercial impact, such
      as lost or awarded business, a move to a competitor, or a stated
      intention to stop purchasing.

13. Return only the required structured output.
"""

# Rule 10 describes Elkem's market position and price strategy. That passage is
# confidential, so it is read from a local file that is not under version control.
# Without the file, the public wording from Appendix A of the report is used, and
# the prompt (and its hash in run manifests) differs from the evaluated one.
PRODUCT_VALUE_CONTEXT_FILE = Path(__file__).with_name("product_value_context.local.txt")
PUBLIC_PRODUCT_VALUE_CONTEXT = """product value in stability_assessments.product_value. [Description
    of Elkem's market position and price strategy, omitted.] Product value
    is whether the customer's behaviour and statements show that it
    continues to accept Elkem's value proposition, or whether it is moving
    towards alternatives or otherwise questioning the value of Elkem's
    offer."""


def _product_value_context():
    if PRODUCT_VALUE_CONTEXT_FILE.exists():
        return PRODUCT_VALUE_CONTEXT_FILE.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")
    return PUBLIC_PRODUCT_VALUE_CONTEXT


SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.replace("__PRODUCT_VALUE_CONTEXT__", _product_value_context())

FINDING_CATEGORIES = [
    "market_intelligence",
    "business_opportunity",
    "complaint",
    "competitor_intelligence",
    "sales_loss",
    "customer_technical_information",
    "sentiment",
]

DEVELOPMENTS = [
    "new",
    "increasing",
    "decreasing",
    "recurring",
    "stable",
    "resolved",
    "unclear",
]

STABILITY_STATUSES = ["strengthening", "stable", "weakening", "unclear"]
RECORD_TYPE_LABELS = {"visit_report": "visit report", "salesforce_case": "case"}
STABILITY_DIMENSIONS = ["product_value"]

_STABILITY_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": STABILITY_STATUSES},
        "rationale": {"type": "string"},
        "supporting_report_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["status", "rationale", "supporting_report_ids"],
    "additionalProperties": False,
}

FINDINGS_SCHEMA = {
    "name": "customer_development_findings",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "insufficient_evidence": {"type": "boolean"},
            "stability_assessments": {
                "type": "object",
                "properties": {dim: _STABILITY_ITEM_SCHEMA for dim in STABILITY_DIMENSIONS},
                "required": STABILITY_DIMENSIONS,
                "additionalProperties": False,
            },
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "finding_type": {
                            "type": "string",
                            "enum": ["risk", "opportunity", "trend"],
                        },
                        "category": {
                            "type": "string",
                            "enum": FINDING_CATEGORIES,
                        },
                        "topic": {"type": "string"},
                        "development": {
                            "type": "string",
                            "enum": DEVELOPMENTS,
                        },
                        "severity": {
                            "type": "string",
                            "enum": ["low", "medium", "high"],
                        },
                        "explanation": {"type": "string"},
                        "supporting_report_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": [
                        "finding_type",
                        "category",
                        "topic",
                        "development",
                        "severity",
                        "explanation",
                        "supporting_report_ids",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["insufficient_evidence", "stability_assessments", "findings"],
        "additionalProperties": False,
    },
}


def _format_report_block(report, flag_fields, mode):
    lines = [
        f"REPORT: {report['key']}",
        f"DATE: {report['date'].date().isoformat() if report['date'] else 'unknown'}",
    ]
    if report.get("record_type"):
        lines.append(f"TYPE: {RECORD_TYPE_LABELS.get(report['record_type'], report['record_type'])}")
    if mode in ("metadata", "combined"):
        for field, label in flag_fields:
            tag = label.upper().replace(" ", "_")
            lines.append(f"{tag}: {report['flags'][field]}")
        lines.append(f"SENTIMENT: {report['sentiment']}")
    if mode in ("text", "combined"):
        lines.append(f"TEXT: {report['text']}")
    return "\n".join(lines)


def _period_label(date):
    return f"{date.year}-H{1 if date.month <= 6 else 2}"


def build_trend_summary(reports, flag_fields):
    """Deterministic per-half-year counts of tags and sentiment.

    Computed in code so the trend itself is auditable; the model only
    interprets it. Undated reports are left out.
    """
    periods = {}
    for r in reports:
        if not r["date"]:
            continue
        periods.setdefault(_period_label(r["date"]), []).append(r)
    if not periods:
        return ""
    lines = ["TREND SUMMARY (pre-computed, per half-year period):"]
    for label in sorted(periods):
        group = periods[label]
        tags = ", ".join(
            f"{name.upper().replace(' ', '_')}={sum(1 for r in group if r['flags'][field])}"
            for field, name in flag_fields
        )
        sentiments = {}
        for r in group:
            sentiments[r["sentiment"]] = sentiments.get(r["sentiment"], 0) + 1
        sentiment_text = ", ".join(f"{k}={v}" for k, v in sorted(sentiments.items()))
        lines.append(f"{label}: reports={len(group)}; {tags}; sentiment: {sentiment_text}")
    return "\n".join(lines)


def build_customer_sequence_text(customer_id, reports, flag_fields, mode="combined"):
    if mode not in ("combined", "metadata", "text"):
        raise ValueError(f"unknown mode: {mode}")
    blocks = [f"CUSTOMER: {customer_id}", ""]
    if mode in ("metadata", "combined"):
        trend = build_trend_summary(reports, flag_fields)
        if trend:
            blocks.extend([trend, ""])
    for report in reports:
        blocks.append(_format_report_block(report, flag_fields, mode))
        blocks.append("")
    return "\n".join(blocks).strip()


def _build_client(max_retries=None):
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    if not endpoint:
        return None, "AZURE_OPENAI_ENDPOINT is not set"

    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    if not api_key:
        return None, "AZURE_OPENAI_API_KEY is not set"

    try:
        from openai import AzureOpenAI
    except ImportError as exc:
        return None, f"missing dependency ({exc}); pip install -r requirements.txt"

    options = {} if max_retries is None else {"max_retries": max_retries}
    client = AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
        **options,
    )
    return client, None


def _price_per_1k(var_name):
    value = os.environ.get(var_name)
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _build_evaluation(reports, parsed, latency_seconds, usage):
    """Operational metrics and a report-ID validity check for one call.

    Report-ID validity goes beyond what the Structured Outputs JSON Schema
    can enforce: the schema can only require supporting_report_ids to be
    strings, not that they belong to this customer's actual report set, so
    a hallucinated ID would otherwise pass schema validation silently.
    """
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)
    reasoning_tokens = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None)

    valid_keys = {r["key"] for r in reports}
    cited_ids = [
        rid
        for finding in parsed.get("findings", [])
        for rid in finding.get("supporting_report_ids", [])
    ]
    for assessment in (parsed.get("stability_assessments") or {}).values():
        cited_ids.extend(assessment.get("supporting_report_ids", []))
    invalid_ids = sorted({rid for rid in cited_ids if rid not in valid_keys})

    cost = None
    price_prompt = _price_per_1k("AZURE_OPENAI_PRICE_PER_1K_PROMPT")
    price_completion = _price_per_1k("AZURE_OPENAI_PRICE_PER_1K_COMPLETION")
    if (
        price_prompt is not None
        and price_completion is not None
        and prompt_tokens is not None
        and completion_tokens is not None
    ):
        cost = (prompt_tokens / 1000) * price_prompt + (completion_tokens / 1000) * price_completion

    return {
        "latency_seconds": round(latency_seconds, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": round(cost, 5) if cost is not None else None,
        "cited_report_ids": len(cited_ids),
        "invalid_report_ids": invalid_ids,
    }


class AnalysisError(Exception):
    """A model call that failed; the message says why."""

def reasoning_effort_for(deployment):
    """Per-deployment setting wins, so a non-reasoning model never receives the parameter."""
    key = "AZURE_OPENAI_REASONING_EFFORT__" + re.sub(r"[^A-Za-z0-9]+", "_", deployment).upper()
    return os.environ.get(key) or os.environ.get("AZURE_OPENAI_REASONING_EFFORT")

def request_analysis(customer_id, reports, flag_fields, deployment=None, mode="combined", client=None):
    """One call with the Appendix A prompt over a customer's chronological
    report sequence.

    Returns (parsed, meta). parsed is the model's findings dict with an added
    "_evaluation" key (operational metrics and report-ID validity); meta holds
    what an experiment log needs to audit the call. Raises AnalysisError on
    any failure so callers can retry or log it.
    """
    deployment = deployment or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
    if not deployment:
        raise AnalysisError("AZURE_OPENAI_DEPLOYMENT is not set")
    if client is None:
        client, error = _build_client()
        if client is None:
            raise AnalysisError(error)

    sequence_text = build_customer_sequence_text(customer_id, reports, flag_fields, mode=mode)

    extra = {}
    effort = reasoning_effort_for(deployment)
    if effort:
        extra["reasoning_effort"] = effort

    start = time.monotonic()
    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": sequence_text},
            ],
            response_format={"type": "json_schema", "json_schema": FINDINGS_SCHEMA},
            **extra,
        )
    except Exception as exc:
        raise AnalysisError(f"request failed: {exc}") from exc
    latency_seconds = time.monotonic() - start

    try:
        choice = response.choices[0]
        parsed = json.loads(choice.message.content)
    except (json.JSONDecodeError, IndexError, AttributeError, TypeError) as exc:
        finish = getattr(response.choices[0], "finish_reason", None) if getattr(response, "choices", None) else None
        raise AnalysisError(f"could not parse model output ({exc}); finish_reason={finish}") from exc

    parsed["_evaluation"] = _build_evaluation(
        reports, parsed, latency_seconds, getattr(response, "usage", None)
    )
    meta = {
        "deployment": deployment,
        "mode": mode,
        "model": getattr(response, "model", None),
        "system_fingerprint": getattr(response, "system_fingerprint", None),
        "finish_reason": getattr(choice, "finish_reason", None),
        "api_version": os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
        "reasoning_effort": effort,
        "temperature": None,
        "max_tokens": None,
        "prompt_chars": len(SYSTEM_PROMPT) + len(sequence_text),
        "n_reports": len(reports),
    }
    return parsed, meta


def analyze_customer(customer_id, reports, flag_fields, deployment=None, mode="combined"):
    """request_analysis for dashboards: any failure is printed and becomes
    None so the rest of a dashboard can still render."""
    try:
        parsed, _ = request_analysis(customer_id, reports, flag_fields, deployment=deployment, mode=mode)
    except AnalysisError as exc:
        print(f"LLM analysis failed: {exc}")
        return None

    evaluation = parsed["_evaluation"]
    print(
        "LLM analysis: {:.2f}s, {} prompt + {} completion tokens, {} invalid report reference(s)".format(
            evaluation["latency_seconds"],
            evaluation["prompt_tokens"] if evaluation["prompt_tokens"] is not None else "?",
            evaluation["completion_tokens"] if evaluation["completion_tokens"] is not None else "?",
            len(evaluation["invalid_report_ids"]),
        )
    )
    return parsed
