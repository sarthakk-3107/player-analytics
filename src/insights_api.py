"""
LLM-powered insight generator.

A FastAPI endpoint that takes structured analytics output (segment stats, A/B
results, churn predictions) and returns a stakeholder-ready narrative paragraph
using gpt-4o-mini.

Why this matters:
    - The JD calls out "communicate results and present findings to a variety of stakeholders"
    - Most analysts write the same kinds of summary paragraphs over and over
    - This is a defensible, narrow LLM use case (not "ChatGPT for everything")

Design notes:
    - Pydantic models enforce structured I/O
    - Prompts are versioned (PROMPT_V1, PROMPT_V2) so you can A/B test them
    - System prompt enforces a specific tone: factual, concise, no hype
    - Numbers in the output are constrained to come from the input - we prompt
      the model not to invent statistics

Run:
    uvicorn src.insights_api:app --reload --port 8000

Then POST to http://localhost:8000/insight with a JSON body matching `InsightRequest`.
"""

import os
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from openai import OpenAI

app = FastAPI(title="Player Analytics Insights")

# Lazy client - only instantiated when an endpoint is actually called
_client: OpenAI | None = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()  # reads OPENAI_API_KEY from env
    return _client


MODEL = "gpt-4o-mini"


# ----- Request / Response models -----

class SegmentStat(BaseModel):
    name: str = Field(..., description="Segment name, e.g. 'whale', 'casual'")
    n_players: int
    metric_value: float
    metric_name: str = Field(..., description="e.g. 'day7_retention', 'arpu'")


class InsightRequest(BaseModel):
    context: Literal["ab_test", "churn", "segment", "cohort"]
    headline_stat: str = Field(..., description="The single most important number, pre-formatted")
    segments: list[SegmentStat] = Field(default_factory=list)
    p_value: float | None = None
    confidence_interval: tuple[float, float] | None = None
    sample_size: int | None = None
    additional_notes: str | None = None


class InsightResponse(BaseModel):
    insight: str
    recommended_action: str
    caveats: list[str]
    model_used: str
    prompt_version: str


# ----- Prompts -----

PROMPT_V1 = """You are a senior product analyst writing for a non-technical stakeholder.

Given the analytics output below, produce:
1. A 2-3 sentence "insight" paragraph stating what happened in plain English.
2. A single "recommended_action" sentence - what should the team do?
3. A list of "caveats" (1-3 short bullets) noting limitations or things to verify.

Rules:
- Use ONLY the numbers provided. Do not invent statistics.
- Be honest about uncertainty: if the p-value is high or the sample is small, say so.
- Avoid hype language ("amazing", "huge", "game-changing"). Be factual.
- Reference specific segments by name when the data warrants it.
- Keep the total response under 120 words.

Return your response as a JSON object with keys: insight, recommended_action, caveats."""


def build_user_prompt(req: InsightRequest) -> str:
    parts = [
        f"Context: {req.context}",
        f"Headline stat: {req.headline_stat}",
    ]
    if req.sample_size is not None:
        parts.append(f"Sample size: {req.sample_size:,}")
    if req.p_value is not None:
        parts.append(f"p-value: {req.p_value:.4f}")
    if req.confidence_interval is not None:
        lo, hi = req.confidence_interval
        parts.append(f"95% CI: [{lo:.4f}, {hi:.4f}]")
    if req.segments:
        parts.append("\nSegment breakdown:")
        for s in req.segments:
            parts.append(f"  - {s.name} (n={s.n_players:,}): {s.metric_name} = {s.metric_value:.4f}")
    if req.additional_notes:
        parts.append(f"\nNotes: {req.additional_notes}")
    return "\n".join(parts)


# ----- Endpoint -----

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}


@app.post("/insight", response_model=InsightResponse)
def generate_insight(req: InsightRequest):
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(500, "OPENAI_API_KEY not set")

    user_prompt = build_user_prompt(req)

    try:
        response = get_client().chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": PROMPT_V1},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.3,
            max_tokens=400,
        )
    except Exception as e:
        raise HTTPException(502, f"LLM call failed: {e}")

    import json
    content = response.choices[0].message.content
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        raise HTTPException(502, f"LLM returned invalid JSON: {content}")

    return InsightResponse(
        insight=parsed.get("insight", ""),
        recommended_action=parsed.get("recommended_action", ""),
        caveats=parsed.get("caveats", []) if isinstance(parsed.get("caveats"), list) else [],
        model_used=MODEL,
        prompt_version="v1",
    )


# ----- Demo: call this directly from a notebook or script -----

def generate_insight_local(req: InsightRequest) -> InsightResponse:
    """Same as the endpoint, but callable directly without running the server."""
    return generate_insight(req)
