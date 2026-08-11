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
async def predict_skin_lesion(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file format. Please upload a JPEG or PNG image.")

    try:
        image_bytes = await file.read()
        tensor = preprocess_image(image_bytes)
        result = derma_model.predict(tensor)
        
        result["disclaimer"] = (
            "DermaAssist is an AI-based educational screening prototype and is NOT "
            "intended to provide medical diagnosis. Always consult a qualified healthcare professional."
        )
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

# 7. AI CLINICAL AGENT ENDPOINT
@app.post("/agent-consult", response_model=AgentConsultResponse)
async def agent_consult(req: AgentConsultRequest):
    """
    Combines PyTorch computer vision classification results with Gemini LLM 
    clinical reasoning to provide detailed diagnostic insights and recommended next steps.
    """
    api_key = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY")

    prompt = f"""
    You are an expert AI Dermatology Clinical Assistant operating within an educational screening framework.
    
    A PyTorch ResNet-18 computer vision classifier analyzed a skin lesion image with the following result:
    - Primary Classification: {req.predicted_class}
    - Model Confidence: {req.confidence * 100:.1f}%
    - Patient Clinical Notes: {req.user_symptomatic_notes}
    
    Provide a highly specific, tailored 3-part medical screening synthesis:
    1. **Overview**: Explain what {req.predicted_class} is in clear, patient-friendly terms.
    2. **Clinical Correlation**: Directly connect the specific symptoms reported ('{req.user_symptomatic_notes}') with the visual finding of {req.predicted_class}. Highlight any red-flag symptoms (e.g., rapid growth, bleeding, color changes) if present.
    3. **Tailored Next Actions**: Provide customized action steps based on the risk tier of {req.predicted_class}:
       - If malignant/high-risk (e.g., Melanoma, Basal Cell Carcinoma): Emphasize urgent dermoscopic biopsy, surgical consult timelines, and immediate protection.
       - If pre-cancerous (e.g., Actinic Keratoses): Discuss field treatment options, cryotherapy, and UV monitoring.
       - If benign/low-risk (e.g., Nevi, Vascular Lesions, Dermatofibroma): Suggest self-monitoring intervals, photography tracking, and optional cosmetic/symptomatic evaluation.

    Keep the tone professional yet empathetic. Always include a brief reminder that this is an AI screening prototype, not a definitive medical diagnosis.
    """

    try:
        if HAS_GENAI and api_key != "YOUR_GEMINI_API_KEY":
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            analysis = response.text
        else:
            # Fallback simulated agent response if API key is not configured
            analysis = (
                f"**Clinical Overview:** {req.predicted_class} has been identified with {req.confidence*100:.1f}% model confidence.\n\n"
                f"**Symptom Correlation:** Patient noted: '{req.user_symptomatic_notes}'. "
                "Changes in size, shape, color, or sensation warrant professional evaluation.\n\n"
                "**Next Steps:** Schedule a routine examination with a certified dermatologist for professional dermoscopy."
            )
            
        return {"agent_analysis": analysis}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")