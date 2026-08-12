import os
import io
import base64
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image

# Import model inference helper
from app.model import predict_lesion_image

# Google GenAI SDK import setup
try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

app = FastAPI(title="DermaAssist AI", version="1.1.0")

# Enable CORS for frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files directory if present
if os.path.exists("app/static"):
    app.mount("/static", StaticFiles(directory="app/static"), name="static")


class AgentConsultRequest(BaseModel):
    predicted_class: str
    confidence: float
    user_symptomatic_notes: str = ""


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = os.path.join("app", "static", "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>DermaAssist AI API is running.</h1>")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image bytes
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Perform model prediction
        predicted_class, confidence, probabilities = predict_lesion_image(image)
        
        # Return properly serialized JSON types
        return JSONResponse(status_code=200, content={
            "status": "success",
            "predicted_class": str(predicted_class),
            "confidence": float(confidence),
            "probabilities": {str(k): float(v) for k, v in probabilities.items()}
        })
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": f"Error processing image: {str(e)}"}
        )


@app.post("/agent-consult")
async def agent_consult(req: AgentConsultRequest):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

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
            return JSONResponse(status_code=200, content={
                "status": "success",
                "clinical_summary": str(response.text)
            })
        else:
            return JSONResponse(
                status_code=500,
                content={"status": "error", "message": "Gemini API key is not configured properly in environment variables."}
            )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": f"Gemini API Error: {str(e)}"}
        )