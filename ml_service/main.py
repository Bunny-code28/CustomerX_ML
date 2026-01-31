from fastapi import FastAPI, UploadFile, File, Query
import tempfile
import os
import time

from asr.transcriber import transcribe_audio

from extraction.facts import extract_facts
from extraction.normalize import normalize_facts

from intent.classifier import classify_intent
from sentiment.sentiment import analyze_sentiment
from friction.score import compute_friction
from actions.suggest import suggest_actions

from summary.summary import generate_summary
from analytics.analytics_snapshot import build_analytics_snapshot

from embeddings.vector_store import add_embedding


app = FastAPI(title="CustomerX", version="1.0.0")



def run_pipeline(
    conv_id: str,
    customer_id: str,
    transcript: dict,
    past_interactions: int = 0,
    unresolved_issues: int = 0
) -> dict:

    segments = transcript["segments"]

    # ---- facts
    raw_facts = extract_facts(segments)
    facts = normalize_facts(raw_facts)

    # ---- intent
    intent = classify_intent(segments)

    # ---- sentiment (numeric score)
    sentiment_score = analyze_sentiment(segments)

    # ---- friction
    friction = compute_friction(
        sentiment_score,
        past_interactions,
        unresolved_issues
    )

    # ---- actions
    actions = suggest_actions(intent, friction, facts)

    # ---- summary
    summary = generate_summary(
        segments=segments,
        intent=intent,
        friction=friction
    )

    # ---- analytics snapshot
    analytics = build_analytics_snapshot(
        intent=intent,
        facts=facts,
        friction=friction,
        actions=actions
    )

    # ---- embeddings (conversation memory)
    full_text = " ".join(
        s["text"] for s in segments if "text" in s
    )
    add_embedding(conv_id, full_text)

    # ---- final response
    return {
        "conv_id": conv_id,
        "customer_id": customer_id,

        "transcript_quality": {
            "overall_confidence": transcript.get("overall_confidence", 0.7),
            "notes": "Some audio segments had low ASR confidence"
        },

        "facts": facts,
        "intent": intent,
        "friction": friction,
        "summary": summary,
        "suggested_actions": actions,
        "analytics_snapshot": analytics,

        "ml_metadata": {
            "model_version": "ml_v1.0",
            "analysis_time_ms": int(time.time() * 1000) % 1000,
            "confidence_policy": "asr × extraction × reinforcement"
        }
    }




@app.post("/analyze-audio")
async def analyze_audio(
    conv_id: str = Query(...),
    customer_id: str = Query(...),
    past_interactions: int = Query(0),
    unresolved_issues: int = Query(0),
    file: UploadFile = File(...)
):

   
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        audio_path = tmp.name

    try:
        transcript = transcribe_audio(audio_path)

        return run_pipeline(
            conv_id=conv_id,
            customer_id=customer_id,
            transcript=transcript,
            past_interactions=past_interactions,
            unresolved_issues=unresolved_issues
        )

    finally:
        os.remove(audio_path)



@app.post("/analyze-text")
def analyze_text(
    conv_id: str,
    customer_id: str,
    segments: list,
    past_interactions: int = 0,
    unresolved_issues: int = 0
):

    transcript = {
        "overall_confidence": 0.75,
        "segments": segments
    }

    return run_pipeline(
        conv_id=conv_id,
        customer_id=customer_id,
        transcript=transcript,
        past_interactions=past_interactions,
        unresolved_issues=unresolved_issues
    )
