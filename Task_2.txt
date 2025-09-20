import nltk
import string
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data (only needed first time)
nltk.download('punkt')
nltk.download('stopwords')

from nltk.corpus import stopwords

# Sample FAQ dataset
faqs = {
    "What is your return policy?": "You can return products within 30 days of purchase.",
    "How can I track my order?": "You can track your order using the tracking ID sent to your email.",
    "Do you offer international shipping?": "Yes, we ship worldwide with extra charges.",
    "How can I contact customer support?": "You can contact support at support@example.com or call 1800-123-456.",
    "What payment methods do you accept?": "We accept credit cards, debit cards, UPI, and PayPal."
}

# Preprocessing function
def preprocess(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [t for t in tokens if t not in stopwords.words("english")]
    return " ".join(tokens)

# Preprocess FAQ questions
questions = list(faqs.keys())
answers = list(faqs.values())
processed_questions = [preprocess(q) for q in questions]

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(processed_questions)

# Chatbot function
def chatbot_response(user_query):
    user_query_processed = preprocess(user_query)
    user_vec = vectorizer.transform([user_query_processed])
    similarity = cosine_similarity(user_vec, tfidf_matrix)
    
    idx = similarity.argmax()
    if similarity[0][idx] < 0.2:  # Threshold for unknown queries
        return "I'm sorry, I don't have an answer for that."
    return answers[idx]

# Chat loop
print("FAQ Chatbot 🤖 (type 'exit' to quit)")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Bot: Goodbye! 👋")
        break
    response = chatbot_response(user_input)
    print("Bot:", response)
