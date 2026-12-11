import os
import json
import chromadb
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
from dotenv import load_dotenv

try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

load_dotenv()

app = FastAPI(title="CyberShield India API")
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="cyber_laws")

with open("cyber_laws.json", "r", encoding="utf-8") as f:
    laws = json.load(f)

for item in laws:
    collection.add(
        ids=[item["id"]],
        documents=[item["summary"]],
        metadatas=[{
            "category": item["category"],
            "it_act": item["it_act_section"],
            "bns": item["bns_section"],
            "golden_hour": item["golden_hour_action"],
            "documents": " | ".join(item["required_documents"])
        }]
    )

class CaseRequest(BaseModel):
    category: str
    story: str

class LawCard(BaseModel):
    code: str
    tag: str
    description: str

class ActionStep(BaseModel):
    title: str
    description: str

class LegalResponse(BaseModel):
    golden_hour_alert: str
    applicable_laws: list[LawCard]
    required_documents: list[str]
    action_steps: list[ActionStep]

@app.get("/")
def serve_homepage():
    return FileResponse("index.html")

@app.post("/analyze", response_model=LegalResponse)
def analyze_case(request: CaseRequest):
    results = collection.query(query_texts=[f"{request.category}: {request.story}"], n_results=2)
    matched = results["metadatas"][0]

    prompt = f"""
    You are CyberShield India, an Indian Cyber Crime Legal Assistant.
    Analyze the victim's incident using ONLY the verified legal references below.
    Generate 2 to 4 applicable law cards (covering both IT Act 2000 and BNS 2023), a clear Golden Hour alert, a mandatory evidence checklist, and 4 step-by-step filing actions.

    Selected Category: {request.category}
    Victim Description: {request.story}

    Verified Legal References:
    {json.dumps(matched, indent=2)}
    """

    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=LegalResponse,
            temperature=0.1
        )
    )
    return json.loads(response.text)
