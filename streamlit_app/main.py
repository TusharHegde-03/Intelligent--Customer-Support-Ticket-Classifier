import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
from typing import Dict, List
import time

# Configuration
st.set_page_config(
    page_title="Intelligent Customer Support Ticket Classifier",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)


BACKEND_URL = "http://localhost:8001/api"


st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .prediction-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #667eea;
        margin: 1rem 0;
    }
    
    .confidence-high {
        background: linear-gradient(90deg, #4CAF50, #45a049);
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
    }
    
    .confidence-medium {
        background: linear-gradient(90deg, #FF9800, #F57C00);
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
    }
    
    .confidence-low {
        background: linear-gradient(90deg, #f44336, #d32f2f);
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
    }
    
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

def check_backend_health() -> bool:
    """Check if backend is accessible"""
    try:
        response = requests.get(f"{BACKEND_URL}/", timeout=5)
        return response.status_code == 200
    except:
        return False

def get_model_status() -> Dict:
    """Get ML model status from backend"""
    try:
        response = requests.get(f"{BACKEND_URL}/model/status", timeout=10)
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        st.error(f"Error getting model status: {e}")
    return {"model_loaded": False}

def classify_ticket(ticket_text: str) -> Dict:
    """Send ticket to backend for classification"""
    try:
        payload = {"ticket_text": ticket_text}
        response = requests.post(f"{BACKEND_URL}/predict", json=payload, timeout=10)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Classification failed: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        st.error(f"Error classifying ticket: {e}")
        return None

def create_ticket(ticket_text: str) -> Dict:
    """Create and store a new ticket"""
    try:
        payload = {"ticket_text": ticket_text}
        response = requests.post(f"{BACKEND_URL}/tickets", json=payload, timeout=10)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Ticket creation failed: {response.status_code}")
            return None
    except Exception as e:
        st.error(f"Error creating ticket: {e}")
        return None

def get_all_tickets() -> List[Dict]:
    """Fetch all tickets from backend"""
    try:
        response = requests.get(f"{BACKEND_URL}/tickets?limit=100", timeout=10)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Failed to fetch tickets: {response.status_code}")
            return []
    except Exception as e:
        st.error(f"Error fetching tickets: {e}")
        return []

def display_prediction_result(result: Dict):
    """Display prediction results in a nice format"""
    if not result:
        return
    
    # Main prediction card
    st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown(f"### 🎯 Predicted Category: **{result['predicted_category']}**")
        st.markdown(f"**Original Text:** {result['ticket_text']}")
    
    with col2:
        confidence = result['confidence']
        if confidence >= 0.8:
            conf_class = "confidence-high"
            conf_text = "High Confidence"
        elif confidence >= 0.6:
            conf_class = "confidence-medium" 
            conf_text = "Medium Confidence"
        else:
            conf_class = "confidence-low"
            conf_text = "Low Confidence"
        
        st.markdown(f'<div class="{conf_class}">', unsafe_allow_html=True)
        st.markdown(f"**{conf_text}**")
        st.markdown(f"**{confidence:.2%}**")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    
    st.markdown("#### 📊 Confidence Scores by Category")
    
    scores_df = pd.DataFrame([
        {"Category": category, "Confidence": score, "Percentage": f"{score:.1%}"}
        for category, score in result['all_scores'].items()
    ]).sort_values('Confidence', ascending=False)
    
    
    fig = px.bar(
        scores_df, 
        x='Confidence', 
        y='Category', 
        orientation='h',
        color='Confidence',
        color_continuous_scale='viridis',
        title="Classification Confidence by Category"
    )
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

def main():
    """Main Streamlit application"""
    
    
    st.markdown("""
    <div class="main-header">
        <h1>🎫 Intelligent Customer Support Ticket Classifier</h1>
        <p>AI-Powered ticket categorization using Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)
    
    
    st.sidebar.header("🔧 System Status")
    
    
    backend_health = check_backend_health()
    model_status = get_model_status()
    
    if backend_health:
        st.sidebar.success("✅ Backend API: Connected")
    else:
        st.sidebar.error("❌ Backend API: Disconnected")
        st.error("Cannot connect to backend API. Please check if the FastAPI server is running.")
        return
    
    if model_status.get("model_loaded", False):
        st.sidebar.success("✅ ML Model: Loaded")
        if model_status.get("classes"):
            st.sidebar.info(f"**Categories:** {', '.join(model_status['classes'])}")
    else:
        st.sidebar.error("❌ ML Model: Not Loaded")
    
    
    tab1, tab2, tab3 = st.tabs(["🔮 Classify Ticket", "📝 Manage Tickets", "📈 Analytics"])
    
    with tab1:
        st.header("Classify New Support Ticket")
        
        
        ticket_text = st.text_area(
            "Enter customer support ticket text:",
            height=150,
            placeholder="Example: I can't log into my account and getting error messages...",
            help="Enter the customer's support request or issue description"
        )
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            classify_btn = st.button("🔍 Classify Ticket", type="primary", use_container_width=True)
        
        with col2:
            save_btn = st.button("💾 Classify & Save", use_container_width=True)
        
        if ticket_text.strip():
            if classify_btn:
                with st.spinner("Classifying ticket..."):
                    result = classify_ticket(ticket_text)
                    if result:
                        display_prediction_result(result)
            
            if save_btn:
                with st.spinner("Creating and classifying ticket..."):
                    result = create_ticket(ticket_text)
                    if result:
                        st.success("✅ Ticket created and classified successfully!")
                        display_prediction_result({
                            'ticket_text': result['ticket_text'],
                            'predicted_category': result.get('predicted_category', 'Unknown'),
                            'confidence': result.get('confidence', 0.0),
                            'all_scores': result.get('all_scores', {}),
                            'processed_at': result.get('created_at')
                        })
        
        
        st.markdown("---")
        st.subheader("Try These Sample Tickets")
        
        sample_tickets = [
            "I can't log into my account, getting authentication error",
            "I was charged twice for my subscription this month", 
            "How do I update my billing information?",
            "What are your different pricing plans?",
            "The app keeps crashing when I upload files",
            "I want to delete my account permanently"
        ]
        
        cols = st.columns(2)
        for i, sample in enumerate(sample_tickets):
            with cols[i % 2]:
                if st.button(f"{sample[:40]}...", key=f"sample_{i}"):
                    with st.spinner("Classifying sample ticket..."):
                        result = classify_ticket(sample)
                        if result:
                            display_prediction_result(result)
    
    with tab2:
        st.header("Ticket Management")
        
        
        tickets = get_all_tickets()
        
        if tickets:
            st.success(f"📋 Found {len(tickets)} tickets")
            
            
            df = pd.DataFrame(tickets)
            
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Total Tickets", len(tickets))
                st.markdown('</div>', unsafe_allow_html=True)
            
            if 'predicted_category' in df.columns:
                categories = df['predicted_category'].value_counts()
                
                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Categories", len(categories))
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col3:
                    avg_confidence = df['confidence'].mean() if 'confidence' in df.columns else 0
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Avg Confidence", f"{avg_confidence:.1%}")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col4:
                    high_conf = (df['confidence'] >= 0.8).sum() if 'confidence' in df.columns else 0
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("High Confidence", high_conf)
                    st.markdown('</div>', unsafe_allow_html=True)
            
            
            st.subheader("Recent Tickets")
            
            
            display_df = df.copy()
            if 'created_at' in display_df.columns:
                display_df['created_at'] = pd.to_datetime(display_df['created_at']).dt.strftime('%Y-%m-%d %H:%M')
            
            
            display_cols = ['ticket_text', 'predicted_category', 'confidence', 'status', 'created_at']
            display_cols = [col for col in display_cols if col in display_df.columns]
            
            st.dataframe(
                display_df[display_cols].head(20), 
                use_container_width=True,
                column_config={
                    "ticket_text": st.column_config.TextColumn("Ticket Text", width="large"),
                    "predicted_category": st.column_config.TextColumn("Category", width="medium"),
                    "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1),
                    "status": st.column_config.TextColumn("Status", width="small"),
                    "created_at": st.column_config.TextColumn("Created", width="medium")
                }
            )
            
        else:
            st.info("No tickets found. Create some tickets in the 'Classify Ticket' tab!")
    
    with tab3:
        st.header("Analytics Dashboard")
        
        tickets = get_all_tickets()
        
        if tickets:
            df = pd.DataFrame(tickets)
            
            col1, col2 = st.columns(2)
            
            with col1:
                if 'predicted_category' in df.columns:
                    st.subheader("📊 Tickets by Category")
                    category_counts = df['predicted_category'].value_counts()
                    
                    fig = px.pie(
                        values=category_counts.values,
                        names=category_counts.index,
                        title="Distribution of Support Tickets by Category"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                if 'confidence' in df.columns:
                    st.subheader("🎯 Confidence Distribution")
                    
                    fig = px.histogram(
                        df, 
                        x='confidence',
                        nbins=20,
                        title="Model Confidence Distribution",
                        labels={'confidence': 'Confidence Score', 'count': 'Number of Tickets'}
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            
            if 'created_at' in df.columns:
                st.subheader("📈 Tickets Over Time")
                df['created_date'] = pd.to_datetime(df['created_at']).dt.date
                daily_counts = df.groupby('created_date').size().reset_index(name='count')
                
                fig = px.line(
                    daily_counts,
                    x='created_date',
                    y='count',
                    title="Daily Ticket Volume",
                    markers=True
                )
                st.plotly_chart(fig, use_container_width=True)
            
        else:
            st.info("No data available for analytics. Create some tickets first!")
    
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; margin-top: 2rem;">
        <p>🚀 Intelligent Customer Support Ticket Classifier | Built with FastAPI + Streamlit + Scikit-learn</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()