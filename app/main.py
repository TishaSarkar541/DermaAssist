import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Dict, Optional

from app.preprocessing import preprocess_image
from app.model import derma_model

# Import Google GenAI library if available
try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# 1. INITIALIZE FASTAPI APP
app = FastAPI(
    title="DermaAssist API & Clinical AI Agent",
    description="AI-Powered Dermatology Screening Assistant built using PyTorch, FastAPI, and Gemini.",
    version="1.1.0"
)

# 2. CONFIGURE CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. MOUNT STATIC FILES FOR FRONTEND
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# 4. RESPONSE & REQUEST SCHEMAS
class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    class_id: int
    all_probabilities: Dict[str, float]
    disclaimer: str

class AgentConsultRequest(BaseModel):
    predicted_class: str
    confidence: float
    user_symptomatic_notes: Optional[str] = "No additional symptoms reported."

class AgentConsultResponse(BaseModel):
    agent_analysis: str

# 5. SERVE FRONTEND AT ROOT URL
@app.get("/")
def read_root():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "DermaAssist API online. Use /docs for API testing."}

# 6. PREDICTION ENDPOINT
@app.post("/predict", response_model=PredictionResponse)
async def agent_consult(req: AgentConsultRequest):
    api_key = os.getenv("GEMINI_API_KEY", "")

    prompt = f"""
    You are an expert AI Dermatology Clinical Assistant operating within an educational screening context.

    A PyTorch ResNet-18 computer vision classifier analyzed a skin lesion image with the following finding:
    - Primary Classification: {req.predicted_class}
    - Model Confidence: {req.confidence * 100:.1f}%
    - Patient Clinical Notes: {req.user_symptomatic_notes}

    Provide a highly specific, tailored 3-part medical screening synthesis:
    1. **Overview**: Explain what {req.predicted_class} is in clear, patient-friendly terms.
    2. **Clinical Correlation**: Directly connect the specific symptoms reported ('{req.user_symptomatic_notes}') to typical presentations of {req.predicted_class}.
    3. **Tailored Next Actions**: Provide customized action steps based on the risk tier:
       - If malignant/high-risk (e.g., Melanoma, Basal Cell Carcinoma): Emphasize urgent clinical evaluation.
       - If pre-cancerous (e.g., Actinic Keratoses): Discuss field treatment options and monitoring.
       - If benign/low-risk (e.g., Nevi, Vascular Lesions, Dermatofibroma): Suggest routine monitoring.

    Keep the tone professional yet empathetic. Always include a brief reminder that this is an AI screening tool and not a formal medical diagnosis.
    """

    try:
        if HAS_GENAI and api_key and api_key != "YOUR_GEMINI_API_KEY":
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model="gemini-flash-latest",
                contents=prompt
            )
            return {"status": "success", "clinical_summary": response.text}
        else:
            raise HTTPException(status_code=500, detail="Gemini API key is not configured properly.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))