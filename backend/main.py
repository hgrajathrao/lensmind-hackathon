import io
import json
import os
import time
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from google import genai
from google.genai import types
from PIL import Image

load_dotenv()
app = FastAPI(title="LensMind API - Agent + RAG")
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
MODEL_ID = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

# --- Mini RAG Knowledge Base (Simulates Lenskart Catalog / Smart Glasses Context) ---
RAG_CATALOG = [
    {"id": "LK-001", "name": "John Jacobs Air Flex", "tags": ["reading", "book", "text", "screen", "blue", "laptop", "gold"], "benefit": "Blue-cut lenses reduce eye strain during long screen or reading sessions."},
    {"id": "LK-002", "name": "Vincent Chase Polarized", "tags": ["sun", "outdoor", "glare", "road", "car", "abstract", "bright"], "benefit": "Polarized UV400 lenses cut harsh glare outdoors."},
    {"id": "LK-003", "name": "Lenskart Hustlr Smart", "tags": ["audio", "music", "glasses", "smart", "hands-free", "tech"], "benefit": "Built-in speakers for hands-free AI audio feedback."},
]

def retrieve_rag_context(user_prompt: str) -> str:
    prompt_lower = user_prompt.lower()
    matches = [item for item in RAG_CATALOG if any(tag in prompt_lower for tag in item["tags"])]
    if not matches:
        matches = RAG_CATALOG[:2]  # default fallback context
    return "\n".join([f"- {m['name']} ({m['id']}): {m['benefit']}" for m in matches])

SYSTEM_INSTRUCTION = """
You are LensMind, a restricted AI Agent running inside Lenskart smart glasses.
GUARDRAIL RULES:
1. Only analyze what is visible in the image, read visible text, or give eyewear/vision recommendations based on the RAG catalog provided.
2. If the user asks unrelated questions (politics, coding, math homework, etc.), refuse politely inside the JSON summary and set category to "out_of_scope".
3. Keep the spoken summary crisp (1-2 short sentences, audio-friendly).
4. Always return valid JSON matching this exact schema:
{
  "category": "vision | text_read | eyewear_rec | out_of_scope",
  "summary": "1-2 short sentences for smart-glasses audio",
  "detected_items": ["item1", "item2"],
  "rag_recommendation": "Matched Lenskart product name + 1-line reason",
  "confidence": 0.92
}
"""

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID}

@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    prompt: str = "Describe what is in front of the wearer or read any text clearly."
):
    start_time = time.time()
    rag_context = retrieve_rag_context(prompt)

    full_prompt = f"""
{SYSTEM_INSTRUCTION}

RAG KNOWLEDGE BASE:
{rag_context}

USER INSTRUCTION:
{prompt}
"""
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents))
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=[img, full_prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
        )
        latency_ms = int((time.time() - start_time) * 1000)
        parsed = json.loads(response.text)
        return {
            "status": "live",
            "latency_ms": latency_ms,
            "model": MODEL_ID,
            "rag_used": True,
            "data": parsed
        }
    except Exception as e:
        # SRE Graceful Degradation / Fallback for flaky hackathon Wi-Fi
        latency_ms = int((time.time() - start_time) * 1000)
        return {
            "status": "fallback",
            "latency_ms": latency_ms,
            "model": MODEL_ID,
            "rag_used": False,
            "error": str(e),
            "data": {
                "category": "vision",
                "summary": "Network fallback active: Unable to reach Gemini API right now. Please retry or check connectivity.",
                "detected_items": ["fallback_mode"],
                "rag_recommendation": "Lenskart Hustlr Smart (LK-003): Works with cached offline prompts.",
                "confidence": 0.0
            }
        }
