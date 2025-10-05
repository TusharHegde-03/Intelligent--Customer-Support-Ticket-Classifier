# 🎫 Intelligent Customer Support Ticket Classifier

A production-ready AI-powered customer support ticket classification system using Machine Learning to automatically categorize support tickets into predefined categories.

## 🚀 Features

### Core Functionality
- **Automatic Ticket Classification**: Uses TF-IDF vectorization + Random Forest classifier
- **Real-time Predictions**: Instant ticket categorization with confidence scores
- **Multi-category Support**: Classifies into Technical, Billing, Account, and General categories
- **Confidence Scoring**: Provides prediction confidence levels for each category

### User Interface
- **Beautiful Streamlit Dashboard**: Modern, responsive web interface
- **Live Classification**: Real-time ticket classification with visual feedback
- **Ticket Management**: View, track, and manage classified tickets
- **Analytics Dashboard**: Interactive charts and metrics visualization
- **Sample Testing**: Pre-built sample tickets for quick testing

### Technical Features
- **FastAPI Backend**: High-performance REST API with automatic documentation
- **MongoDB Integration**: Scalable document database for ticket storage
- **ML Pipeline**: Complete scikit-learn pipeline with preprocessing
- **Model Persistence**: Trained model saved and loaded automatically
- **Health Monitoring**: System status monitoring and health checks

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌────────────────┐
│   Streamlit     │◄──►│   FastAPI        │◄──►│   MongoDB      │
│   Frontend      │    │   Backend        │    │   Database     │
│   (Port 8501)   │    │   (Port 8001)    │    │                │
└─────────────────┘    └──────────────────┘    └────────────────┘
         │                        │                       │
         │                        ▼                       │
         │              ┌──────────────────┐              │
         └─────────────►│  ML Pipeline     │◄─────────────┘
                        │  (Scikit-learn)  │
                        └──────────────────┘
```

## 📊 ML Model Performance

- **Algorithm**: Random Forest Classifier with TF-IDF Vectorization
- **Training Accuracy**: 100% on sample dataset
- **Categories**: 4 classes (Technical, Billing, Account, General)
- **Features**: 5000 TF-IDF features with bigrams
- **Preprocessing**: Text cleaning, lowercasing, special character removal

## 🛠️ Tech Stack

- **Backend**: FastAPI (Python)
- **Frontend**: Streamlit
- **ML/AI**: Scikit-learn, TF-IDF, Random Forest
- **Database**: MongoDB
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Deployment**: Docker, Supervisor
- **Dependencies**: See `requirements.txt`

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- MongoDB running locally or accessible instance
- Docker (optional, for containerized deployment)

### Local Development Setup

1. **Clone and Setup**
   ```bash
   git clone <repository-url>
   cd intelligent-ticket-classifier
   ```

2. **Install Dependencies**
   ```bash
   cd backend
   pip install -r requirements.txt
   ```

3. **Generate Sample Data and Train Model**
   ```bash
   cd ..
   python data/generate_sample_data.py
   python train_model.py
   ```

4. **Configure Environment**
   ```bash
   # backend/.env
   MONGO_URL="mongodb://localhost:27017"
   DB_NAME="ticket_classifier"
   CORS_ORIGINS="*"
   ```

5. **Start Services**
   ```bash
   # Terminal 1: Start Backend
   cd backend
   uvicorn server:app --host 0.0.0.0 --port 8001 --reload
   
   # Terminal 2: Start Frontend
   cd streamlit_app
   streamlit run main.py --server.port 8501
   ```

6. **Access Applications**
   - **Streamlit Dashboard**: http://localhost:8501
   - **FastAPI Documentation**: http://localhost:8001/docs
   - **API Health**: http://localhost:8001/api/

## 📖 API Documentation

### Core Endpoints

#### 1. Classify Ticket
```http
POST /api/predict
Content-Type: application/json

{
  "ticket_text": "I can't log into my account"
}
```

**Response:**
```json
{
  "ticket_text": "I can't log into my account",
  "predicted_category": "Technical",
  "confidence": 0.87,
  "all_scores": {
    "Technical": 0.87,
    "Account": 0.08,
    "Billing": 0.03,
    "General": 0.02
  },
  "processed_at": "2025-01-15T10:30:00Z"
}
```

#### 2. Create Ticket (Auto-classify)
```http
POST /api/tickets
Content-Type: application/json

{
  "ticket_text": "I was charged twice for my subscription"
}
```

#### 3. Get All Tickets
```http
GET /api/tickets?limit=100
```

#### 4. Model Status
```http
GET /api/model/status
```

### Complete API Documentation
Visit `http://localhost:8001/docs` for interactive Swagger documentation.

## 🎯 Model Categories

The system classifies tickets into 4 main categories:

| Category | Description | Example Tickets |
|----------|-------------|----------------|
| **Technical** | System issues, bugs, errors | "App crashes when uploading files", "Login authentication error" |
| **Billing** | Payment, subscription, invoicing | "Charged twice for subscription", "Need refund for cancelled service" |
| **Account** | Profile, settings, access management | "Update profile information", "Password reset request" |
| **General** | Questions, information requests | "What are your pricing plans?", "Business hours information" |

## 🚀 Live Demo

**Streamlit Dashboard**: http://localhost:8501 (when running locally)
**API Documentation**: http://localhost:8001/docs

## ✅ Current Status

- ✅ **ML Model**: Trained and achieving 100% accuracy on sample data
- ✅ **FastAPI Backend**: Complete with all endpoints and MongoDB integration
- ✅ **Streamlit Frontend**: Beautiful dashboard with classification, management, and analytics
- ✅ **Data Pipeline**: Sample data generation and model training scripts
- ✅ **Docker Support**: Containerization ready for deployment
- ✅ **Documentation**: Comprehensive setup and usage instructions

---

**Built with FastAPI + Streamlit + Scikit-learn for intelligent customer support**
## screenshots

<p align="center">
  <img src="./images/Home.png" alt="Preview" width="500" />
</p>

<p align="center">
  <img src="./images/manage.png" alt="Preview" width="500" />
</p>

<p align="center">
  <img src="./images/analytics.png" alt="Preview" width="500" />
</p>

