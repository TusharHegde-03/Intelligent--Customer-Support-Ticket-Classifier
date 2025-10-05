import pandas as pd
import numpy as np
from datetime import datetime, timedelta


np.random.seed(42)


categories = {
    'Technical': [
        "My account is not loading properly", 
        "I can't log into my account",
        "The app crashes when I try to upload files",
        "Payment processing error occurred",
        "Website is running very slowly",
        "I'm getting a 500 server error",
        "Features are not working as expected",
        "Cannot access my dashboard",
        "App keeps freezing on startup"
    ],
    'Billing': [
        "I was charged twice for the same service",
        "I want to cancel my subscription",
        "Need help with payment method update", 
        "Refund request for cancelled service",
        "Questions about my monthly bill",
        "Upgrade to premium plan",
        "Invoice is showing wrong amount",
        "Auto-renewal turned off but still charged",
        "Need receipt for tax purposes"
    ],
    'Account': [
        "Need to update my profile information",
        "Forgot my password, need reset",
        "Want to delete my account permanently",
        "How to change my email address",
        "Need to update contact details", 
        "Account got suspended, please help",
        "Cannot verify my email address",
        "Two-factor authentication setup",
        "Lost access to phone number on account"
    ],
    'General': [
        "How do I use this feature?",
        "What are your business hours?", 
        "Need information about pricing plans",
        "How to contact customer support?",
        "Where can I find user documentation?",
        "Is there a mobile app available?",
        "How to integrate with third party tools?",
        "What security measures do you have?",
        "How to export my data?"
    ]
}


data = []
for category, issues in categories.items():
    for issue in issues:
        
        for i in range(20): 
            
            variations = [
                issue,
                issue + " Please help urgently!",
                f"Hi, {issue.lower()}. Thanks",
                f"URGENT: {issue}",
                f"Hello support team, {issue.lower()}. Looking forward to your response.",
                issue.replace("I", "We").replace("my", "our"),
                issue + " This is very important.",
                f"Quick question: {issue.lower()}?",
                issue + " Can you assist me with this?",
                f"Issue: {issue}"
            ]
            
           
            ticket_text = np.random.choice(variations)
            
            
            if np.random.random() < 0.3:
                noise_words = ["Thanks", "Please help", "Urgent", "ASAP", "Best regards"]
                ticket_text += f" {np.random.choice(noise_words)}"
            
            
            priority = np.random.choice(['Low', 'Medium', 'High'], p=[0.5, 0.3, 0.2])
            created_date = datetime.now() - timedelta(days=np.random.randint(1, 365))
            
            data.append({
                'ticket_id': f"TKT{len(data)+1:06d}",
                'ticket_text': ticket_text,
                'category': category,
                'priority': priority,
                'created_date': created_date.strftime('%Y-%m-%d %H:%M:%S'),
                'status': np.random.choice(['Open', 'Closed', 'Pending'], p=[0.3, 0.5, 0.2])
            })


df = pd.DataFrame(data)
df = df.sample(frac=1).reset_index(drop=True)


df.to_csv('data/customer_support_tickets.csv', index=False)
print(f"Generated {len(df)} sample tickets")
print(f"Category distribution:")
print(df['category'].value_counts())
print(f"\nFirst 5 records:")
print(df.head())