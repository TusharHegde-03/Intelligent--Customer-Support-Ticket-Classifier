from fastapi import FastAPI, APIRouter, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import uuid
from datetime import datetime, timezone
import joblib
import re


import pandas as pd
import numpy as np

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')


mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]


MODEL_PATH = "../models/ticket_classifier.pkl"
ml_model = None

def load_ml_model():
    """Load the trained ML model"""
    global ml_model
    try:
        ml_model = joblib.load(MODEL_PATH)
        print(f"✅ ML Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Error loading ML model: {e}")
        ml_model = None

def preprocess_text(text):
    """Clean and preprocess text data"""
    if pd.isna(text):
        return ""
    

    text = str(text).lower()
    
    
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
   
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


app = FastAPI(title="Intelligent Ticket Classifier API", version="1.0.0")


api_router = APIRouter(prefix="/api")


class TicketClassifyRequest(BaseModel):
    ticket_text: str

class TicketClassifyResponse(BaseModel):
    ticket_text: str
    predicted_category: str
    confidence: float
    all_scores: Dict[str, float]
    processed_at: datetime

class Ticket(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    ticket_text: str
    predicted_category: Optional[str] = None
    confidence: Optional[float] = None
    all_scores: Optional[Dict[str, float]] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = "Open"

class TicketCreate(BaseModel):
    ticket_text: str

class StatusCheck(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class StatusCheckCreate(BaseModel):
    client_name: str


@api_router.post("/predict", response_model=TicketClassifyResponse)
async def classify_ticket(request: TicketClassifyRequest):
    """Classify a support ticket using ML model"""
    if not ml_model:
        raise HTTPException(status_code=500, detail="ML model not loaded")
    
    try:
        
        cleaned_text = preprocess_text(request.ticket_text)
        
        if not cleaned_text.strip():
            raise HTTPException(status_code=400, detail="Ticket text is empty or invalid")
        
        
        prediction = ml_model.predict([cleaned_text])[0]
        probabilities = ml_model.predict_proba([cleaned_text])[0]
        
        
        classes = ml_model.classes_
        all_scores = dict(zip(classes, probabilities))
        confidence = max(probabilities)
        
        response = TicketClassifyResponse(
            ticket_text=request.ticket_text,
            predicted_category=prediction,
            confidence=confidence,
            all_scores=all_scores,
            processed_at=datetime.now(timezone.utc)
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@api_router.post("/tickets", response_model=Ticket)
async def create_ticket(ticket_create: TicketCreate):
    """Create a new ticket and automatically classify it"""
    try:
        
        ticket = Ticket(ticket_text=ticket_create.ticket_text)
        
        
        if ml_model:
            try:
                cleaned_text = preprocess_text(ticket_create.ticket_text)
                if cleaned_text.strip():
                    prediction = ml_model.predict([cleaned_text])[0]
                    probabilities = ml_model.predict_proba([cleaned_text])[0]
                    classes = ml_model.classes_
                    
                    ticket.predicted_category = prediction
                    ticket.confidence = float(max(probabilities))
                    ticket.all_scores = dict(zip(classes, [float(p) for p in probabilities]))
            except Exception as e:
                print(f"Classification error: {e}")
        
        
        ticket_dict = ticket.dict()
        
        ticket_dict['created_at'] = ticket.created_at.isoformat()
        
        await db.tickets.insert_one(ticket_dict)
        return ticket
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating ticket: {str(e)}")

@api_router.get("/tickets", response_model=List[Ticket])
async def get_tickets(limit: int = 100):
    """Get all tickets from database"""
    try:
        tickets = await db.tickets.find().sort("created_at", -1).to_list(limit)
        
        for ticket in tickets:
            if 'created_at' in ticket and isinstance(ticket['created_at'], str):
                ticket['created_at'] = datetime.fromisoformat(ticket['created_at'])
        
        return [Ticket(**ticket) for ticket in tickets]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching tickets: {str(e)}")

@api_router.get("/model/status")
async def get_model_status():
    """Get ML model status and statistics"""
    return {
        "model_loaded": ml_model is not None,
        "model_path": MODEL_PATH,
        "classes": list(ml_model.classes_) if ml_model else None,
        "timestamp": datetime.now(timezone.utc)
    }


@api_router.get("/")
async def root():
    return {"message": "Intelligent Ticket Classifier API", "status": "active"}

@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.dict()
    status_obj = StatusCheck(**status_dict)
    await db.status_checks.insert_one(status_obj.dict())
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    status_checks = await db.status_checks.find().to_list(1000)
    return [StatusCheck(**status_check) for status_check in status_checks]


app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("startup")
async def startup_event():
    """Load ML model on startup"""
    load_ml_model()

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
