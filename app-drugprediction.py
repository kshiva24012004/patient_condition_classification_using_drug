#!/usr/bin/env python
# coding: utf-8

# In[16]:


import streamlit as st
import joblib
import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -------------------------
# Load saved objects
# -------------------------

model = joblib.load( "linearsvc_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
le = joblib.load("label_encoder.pkl")
df = pd.read_csv("cleaned_drugsCom_raw.csv")

# -------------------------
# Text preprocessing
# -------------------------

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return ' '.join(words)

# -------------------------
# Prediction function
# -------------------------

def predict_condition(review):
    cleaned = clean_text(review)
    vectorized = tfidf.transform([cleaned])
    prediction = model.predict(vectorized)
    condition = le.inverse_transform(prediction)[0]
    return condition

# -------------------------
# Drug recommendation
# -------------------------

def recommend_drugs(condition_name):
    top_drugs = (
        df[df['condition'] == condition_name]
        .groupby('drugName')['rating']
        .mean()
        .sort_values(ascending=False)
        .head(3)
    )
    return top_drugs

# -------------------------
# Streamlit UI
# -------------------------

st.title("Patient Condition Classification & Drug Recommendation")

st.write("Enter your review below:")

user_input = st.text_area("Review Text")

if st.button("Predict"):

    if user_input.strip() == "":
        st.warning("Please enter a review.")
    else:
        predicted_condition = predict_condition(user_input)

        st.success(f"Predicted Condition: {predicted_condition}")

        st.subheader("Top Recommended Drugs:")
        recommendations = recommend_drugs(predicted_condition)

        st.write(recommendations)


# In[12]:


import os
print(os.getcwd())


# In[13]:


import os
print(os.listdir())


# In[ ]:




