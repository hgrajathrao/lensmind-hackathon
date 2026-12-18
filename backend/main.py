import io
import os
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from google import genai
from PIL import Image

load_dotenv()
app = FastAPI(title="LensMind API")
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...), prompt: str = "You are an AI assistant inside smart glasses. Describe what is in front of the wearer or read any text clearly in 1-2 short sentences."):
    contents = await file.read()
    img = Image.open(io.BytesIO(contents))
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[img, prompt],
    )
    return {"output": response.text}
