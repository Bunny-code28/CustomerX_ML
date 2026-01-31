from fastapi import FastAPI, UploadFile, File
from typing import List, Dict
import time
import tempfile
import shutil

# --- Pipeline imports ---
from asr.transcriber import transcribe_audio
from extraction.facts import extract_facts
from extraction.normalize import normalize_facts
from intent.classifier import classify_intent
from sentiment.sentiment import analyze_sentiment
from friction.score import compute_friction
from actions.suggest import suggest_actions
from summary.summary import generate_summary
from analytics.analytics_snapshot import build_analytics_snapshot

app = FastAPI(title="ML Conversation Intelligence Service")


def run_pipeline(
    conv_id: str,
    customer_id: str,
    segments: List[Dict],
    transcript_meta: Dict | None = None,
    past_interactions: int = 0,
    unresolved_issues: int = 0,
):
    start_time = time.time()

    # -------- Facts --------
    raw_facts = extract_facts(segments)
    facts = normalize_facts(raw_facts)

    # -------- Intent --------
    intent = classify_intent(segments)

    # -------- Sentiment --------
    sentiment = analyze_sentiment(segments)

    # -------- Friction --------
    friction = compute_friction(
        sentiment_score=sentiment["score"],
        past_interactions=past_interactions,
        unresolved_issues=unresolved_issues
    )

    # -------- Actions --------
    actions = suggest_actions(intent, friction, facts)

    # -------- Summary --------
    summary = generate_summary(segments, intent, friction)

    # -------- Analytics --------
    analytics = build_analytics_snapshot(
        intent=intent,
        friction=friction,
        actions=actions
    )

    # -------- Transcript quality --------
    transcript_quality = transcript_meta or {
        "overall_confidence": round(
            sum(s.get("confidence", 0.7) for s in segments) / max(len(segments), 1),
            2
        ),
        "notes": "Text-based input"
    }

    return {
        "conv_id": conv_id,
        "customer_id": customer_id,

        "transcript_quality": transcript_quality,

        "facts": facts,
        "intent": intent,
        "friction": friction,
        "summary": summary,
        "suggested_actions": actions,

        "analytics_snapshot": analytics,

        "ml_metadata": {
            "model_version": "ml_v1.0",
            "analysis_time_ms": int((time.time() - start_time) * 1000),
            "confidence_policy": "asr × extraction × reinforcement"
        }
    }


@app.post("/analyze-text")
def analyze_text(payload: Dict):
    """
    Expected payload:
    {
      "conv_id": "c_1001",
      "customer_id": "u_78",
      "messages": [
        {"speaker": "customer", "text": "I want a refund", "confidence": 0.9}
      ]
    }
    """

    segments = [
        {
            "segment_id": f"seg_{i}",
            "speaker": msg.get("speaker", "customer"),
            "text": msg["text"],
            "confidence": msg.get("confidence", 0.85)
        }
        for i, msg in enumerate(payload["messages"])
    ]

    return run_pipeline(
        conv_id=payload["conv_id"],
        customer_id=payload["customer_id"],
        segments=segments
    )


@app.post("/analyze-email")
def analyze_email(payload: Dict):
    """
    Expected payload:
    {
      "conv_id": "c_email_01",
      "customer_id": "u_78",
      "subject": "Refund request",
      "body": "I want a refund for order 1234"
    }
    """

    segments = [
        {
            "segment_id": "seg_email",
            "speaker": "customer",
            "text": f"{payload.get('subject', '')}. {payload['body']}",
            "confidence": 0.9
        }
    ]

    return run_pipeline(
        conv_id=payload["conv_id"],
        customer_id=payload["customer_id"],
        segments=segments
    )



@app.post("/analyze-audio")
def analyze_audio(
    conv_id: str,
    customer_id: str,
    file: UploadFile = File(...)
):
    # Save audio temporarily (Whisper needs a file path)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        shutil.copyfileobj(file.file, tmp)
        audio_path = tmp.name

    transcript = transcribe_audio(audio_path)

    return run_pipeline(
        conv_id=conv_id,
        customer_id=customer_id,
        segments=transcript["segments"],
        transcript_meta={
            "overall_confidence": transcript["overall_confidence"],
            "notes": "Generated from ASR + diarization"
        }
    )
