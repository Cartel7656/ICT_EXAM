import streamlit as st
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model and tokenizer
model = tf.keras.models.load_model('lstm_sentiment_model.h5')
with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

max_len = 100  # should match what you used in training

def clean_text(text):
    import re, string
    import nltk
    from nltk.corpus import stopwords
    nltk.download('stopwords')
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}0-9]", " ", text)
    text = re.sub(r"\s+", " ", text)
    stop_words = set(stopwords.words('english'))
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

st.title("Amazon Review Sentiment Classifier (LSTM)")

review = st.text_area("Enter a product review:")

if st.button("Predict Sentiment"):
    cleaned = clean_text(review)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_len)
    pred_prob = model.predict(padded)[0][0]
    sentiment = "Positive" if pred_prob >= 0.5 else "Negative"
    st.write(f"**Sentiment:** {sentiment} ({pred_prob:.2f} probability)")