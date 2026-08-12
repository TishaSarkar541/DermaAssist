import os
import io
import traceback
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
from dotenv import load_dotenv

# Force loading of local .env file
load_dotenv(override=True)

# Flexible import handling for app.model to prevent Render deployment crashes
try:
    from app.model import predict_lesion_image
except ImportError:
    try:
        from app.model import predict as predict_lesion_image
    except ImportError:
        try:
            from app.model import predict_image as predict_lesion_image
        except ImportError:
            from app.model import predict_lesion as predict_lesion_image

# Google GenAI SDK import
try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

app = FastAPI(title="DermaAssist AI", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        predicted_class, confidence, probabilities = predict_lesion_image(image)
        prob_dict = {str(k): float(v) for k, v in probabilities.items()}
        
        return JSONResponse(status_code=200, content={
            "status": "success",
            "predicted_class": str(predicted_class),
            "prediction": str(predicted_class),
            "confidence": float(confidence),
            "probabilities": prob_dict,
            "class_probabilities": prob_dict,
            "all_probabilities": prob_dict
        })
    except Exception as e:
        return JSONResponse(
            status_code=200,
            content={"status": "error", "message": f"Error processing image: {str(e)}"}
        )


@app.post("/agent-consult")
async def agent_consult(req: AgentConsultRequest):
    raw_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not raw_key or raw_key == "YOUR_GEMINI_API_KEY":
        msg = "GEMINI_API_KEY is not configured in environment variables."
        return JSONResponse(status_code=200, content={
            "status": "error", "message": msg, "clinical_summary": msg,
            "summary": msg, "response": msg, "agent_synthesis": msg, "synthesis": msg
        })

    if not HAS_GENAI:
        msg = "google-genai package is not installed."
        return JSONResponse(status_code=200, content={
            "status": "error", "message": msg, "clinical_summary": msg,
            "summary": msg, "response": msg, "agent_synthesis": msg, "synthesis": msg
        })

    prompt = f"""
    You are an expert AI Dermatology Clinical Assistant operating within an educational screening context.

    A PyTorch ResNet-18 computer vision classifier analyzed a skin lesion image with the following finding:
    - Primary Classification: {req.predicted_class}
    - Model Confidence: {req.confidence * 100:.1f}%
    - Patient Clinical Notes: {req.user_symptomatic_notes}

    Provide a highly specific, tailored 3-part medical screening synthesis:
    1. Overview: Explain what {req.predicted_class} is in clear, patient-friendly terms.
    2. Clinical Correlation: Directly connect the specific symptoms reported ('{req.user_symptomatic_notes}') to typical presentations of {req.predicted_class}.
    3. Tailored Next Actions: Provide customized action steps based on the risk tier.

    Keep the tone professional yet empathetic. Always include a brief reminder that this is an AI screening tool and not a formal medical diagnosis.
    """

    try:
        client = genai.Client(api_key=raw_key)
        
        # Primary call using gemini-2.0-flash
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt
        )

        output_text = None
        if hasattr(response, "text") and response.text:
            output_text = str(response.text)
        elif hasattr(response, "candidates") and response.candidates:
            output_text = str(response.candidates[0].content.parts[0].text)

        if output_text:
            return JSONResponse(status_code=200, content={
                "status": "success",
                "clinical_summary": output_text,
                "summary": output_text,
                "response": output_text,
                "agent_synthesis": output_text,
                "synthesis": output_text,
                "message": output_text
            })
        else:
            msg = "Gemini API returned a response without valid text content."
            return JSONResponse(status_code=200, content={
                "status": "error", "message": msg, "clinical_summary": msg,
                "summary": msg, "response": msg, "agent_synthesis": msg, "synthesis": msg
            })

    except Exception as e:
        error_details = traceback.format_exc()
        print("--- GEMINI API EXCEPTION DETAILS ---")
        print(error_details)
        
        msg = f"Gemini API Error: {str(e)}"
        return JSONResponse(status_code=200, content={
            "status": "error", "message": msg, "clinical_summary": msg,
            "summary": msg, "response": msg, "agent_synthesis": msg, "synthesis": msg
        })