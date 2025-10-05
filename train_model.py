import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import joblib
import re
import string
from datetime import datetime
import seaborn as sns
import matplotlib.pyplot as plt

class TicketClassifier:
    def __init__(self):
        self.pipeline = None
        self.label_encoder = None
        
    def preprocess_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        
        text = str(text).lower()
        
        
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def prepare_data(self, df):
        """Prepare data for training"""
        
        df['cleaned_text'] = df['ticket_text'].apply(self.preprocess_text)
        
        
        df = df[df['cleaned_text'].str.len() > 0]
        
        return df['cleaned_text'], df['category']
    
    def train(self, csv_path):
        """Train the model"""
        print("Loading data...")
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} tickets")
        
        
        X, y = self.prepare_data(df)
        
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                stop_words='english',
                min_df=2,
                max_df=0.95
            )),
            ('classifier', RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2
            ))
        ])
        
        print("Training model...")
        self.pipeline.fit(X_train, y_train)
        
        
        y_pred = self.pipeline.predict(X_test)
        
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nModel Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.pipeline.classes_,
                   yticklabels=self.pipeline.classes_)
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('./models/confusion_matrix.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        
        self.analyze_feature_importance(X_train, y_train)
        
        return accuracy
    
    def analyze_feature_importance(self, X_train, y_train):
        """Analyze most important features for each category"""
        print("\nAnalyzing feature importance...")
        
        
        feature_names = self.pipeline['tfidf'].get_feature_names_out()
        
        
        rf = self.pipeline['classifier']
        
        
        importance = rf.feature_importances_
        
        
        top_indices = np.argsort(importance)[-50:]  
        
        print("\nTop 20 most important features:")
        for i in reversed(top_indices[-20:]):
            print(f"{feature_names[i]}: {importance[i]:.4f}")
    
    def predict(self, text):
        """Predict category for a single text"""
        if not self.pipeline:
            raise ValueError("Model not trained yet!")
        
        cleaned_text = self.preprocess_text(text)
        prediction = self.pipeline.predict([cleaned_text])[0]
        probabilities = self.pipeline.predict_proba([cleaned_text])[0]
        
        
        classes = self.pipeline.classes_
        confidence_scores = dict(zip(classes, probabilities))
        
        return {
            'predicted_category': prediction,
            'confidence': max(probabilities),
            'all_scores': confidence_scores
        }
    
    def save_model(self, model_path):
        """Save the trained model"""
        if not self.pipeline:
            raise ValueError("No model to save!")
        
        joblib.dump(self.pipeline, model_path)
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path):
        """Load a trained model"""
        self.pipeline = joblib.load(model_path)
        print(f"Model loaded from {model_path}")

if __name__ == "__main__":
    
    classifier = TicketClassifier()
    
    
    print("Starting model training...")
    accuracy = classifier.train('./data/customer_support_tickets.csv')
    
    
    classifier.save_model("./models/ticket_classifier.pkl")
    

    print("\n" + "="*50)
    print("Testing with sample tickets:")
    print("="*50)
    
    test_tickets = [
        "I can't log into my account, getting error message",
        "I was charged twice for my subscription this month",
        "How do I change my password?",
        "What are your pricing plans for businesses?"
    ]
    
    for ticket in test_tickets:
        result = classifier.predict(ticket)
        print(f"\nTicket: '{ticket}'")
        print(f"Predicted Category: {result['predicted_category']}")
        print(f"Confidence: {result['confidence']:.2f}")
        print("All scores:", {k: f"{v:.2f}" for k, v in result['all_scores'].items()})
    
    print(f"\n✅ Model training completed successfully!")
    print(f"Final Accuracy: {accuracy*100:.2f}%")
    print(f" Model saved to: ../models/ticket_classifier.pkl")