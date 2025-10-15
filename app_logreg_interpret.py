import streamlit as st
import pickle
import numpy as np
import re
import string
import random

# Function to preprocess the input word, just like in training
def preprocess_word(word):
    word = word.lower()
    word = re.sub(f"[{re.escape(string.punctuation)}0-9]", "", word)
    word = word.strip()
    return word

# Load your trained Logistic Regression model and TF-IDF vectorizer
with open("logreg_model.pkl", "rb") as f:
    lr = pickle.load(f)
with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

st.title("Top Positive or Negative Words Similar to Input Word (Logistic Regression)")

# Show some example words to help the user
feature_names = np.array(tfidf.get_feature_names_out())
example_words = random.sample(list(feature_names), 10)
st.write('Example vocabulary words:', ', '.join(example_words))

word = st.text_input("Enter a word:")

if word:
    processed_word = preprocess_word(word)
    coefs = lr.coef_[0]

    if processed_word in feature_names:
        idx = np.where(feature_names == processed_word)[0][0]
        coef = coefs[idx]
        st.write(f"Coefficient for '{processed_word}': {coef:.4f}")

        if coef >= 0:
            # Top positive words overall
            top_pos_idx = np.argsort(coefs)[-20:][::-1]
            st.markdown("#### Top Positive Words (by coefficient):")
            for i in top_pos_idx:
                st.write(f"{feature_names[i]}: {coefs[i]:.4f}")
        else:
            # Top negative words overall
            top_neg_idx = np.argsort(coefs)[:20]
            st.markdown("#### Top Negative Words (by coefficient):")
            for i in top_neg_idx:
                st.write(f"{feature_names[i]}: {coefs[i]:.4f}")
    else:
        st.write("Word not in vocabulary. Please try another word or check your spelling/case.")
else:
    st.write("Enter a word above to see results.")

st.markdown("""
---
**Note:**  
- Enter words in lowercase, without punctuation or numbers, as used during model training.
- The lists below show the most positive and negative words as determined by your Logistic Regression model coefficients.
""")