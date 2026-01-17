import streamlit as st
import nltk
import spacy
import re
import pandas as pd
import matplotlib.pyplot as plt

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer, LancasterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

from gensim.models import Word2Vec

nltk.download("punkt")
nltk.download("stopwords")

nlp = spacy.load("en_core_web_sm")

st.set_page_config(page_title="NLP Preprocessing", layout="wide")
st.title("NLP Preprocessing Tool")
st.write("Tokenization, Regex Text Cleaning, Stemming, Lemmatization, TF-IDF, Word2Vec Embedding")

text = st.text_area(
    "Enter text for NLP Preprocessing",
    height=150,
    placeholder="Example: Devansh is the HOD of HIT and loves NLP!"
)

option = st.sidebar.radio(
    "Select NLP Technique",
    [
        "Tokenization",
        "Text Cleaning (Regex)",
        "Stemming",
        "Lemmatization",
        "TF-IDF",
        "Word2Vec Embedding"
    ]
)

def regex_clean_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"http\S+|www\S+|https\S+", "", t)
    t = re.sub(r"[^a-zA-Z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

if st.button("Process Text"):
    if text.strip() == "":
        st.warning("Please enter some text.")
        st.stop()

    if option == "Tokenization":
        st.subheader("Tokenization Output")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("### Sentence Tokenization")
            sentences = sent_tokenize(text)
            st.write(sentences)

        with col2:
            st.markdown("### Word Tokenization")
            words = word_tokenize(text)
            st.write(words)

        with col3:
            st.markdown("### Character Tokenization")
            characters = list(text)
            st.write(characters)

    elif option == "Text Cleaning (Regex)":
        st.subheader("Text Cleaning Output (Regex)")

        cleaned_text = regex_clean_text(text)

        st.markdown("### Original Text")
        st.write(text)

        st.markdown("### Cleaned Text (Regex Applied)")
        st.write(cleaned_text)

    elif option == "Stemming":
        st.subheader("Stemming Output")

        words = word_tokenize(text)

        porter = PorterStemmer()
        lancaster = LancasterStemmer()

        porter_stem = [porter.stem(word) for word in words]
        lancaster_stem = [lancaster.stem(word) for word in words]

        df = pd.DataFrame({
            "Original Word": words,
            "Porter Stemmer": porter_stem,
            "Lancaster Stemmer": lancaster_stem
        })

        st.dataframe(df, use_container_width=True)

    elif option == "Lemmatization":
        st.subheader("Lemmatization using spaCy")

        doc = nlp(text)
        data = [(token.text, token.pos_, token.lemma_) for token in doc]

        df = pd.DataFrame(data, columns=["Word", "POS", "Lemma"])
        st.dataframe(df, use_container_width=True)

    elif option == "TF-IDF":
        st.subheader("TF-IDF Representation")

        vectorizer = TfidfVectorizer()
        X = vectorizer.fit_transform([text])

        vocab = vectorizer.get_feature_names_out()
        scores = X.toarray()[0]

        df = pd.DataFrame({
            "Word": vocab,
            "TF-IDF Score": scores
        }).sort_values(by="TF-IDF Score", ascending=False)

        st.markdown("### TF-IDF Table")
        st.dataframe(df, use_container_width=True)

        st.markdown("### TF-IDF Score Distribution (Top 10)")
        top_n = 10
        df_top = df.head(top_n)

        fig, ax = plt.subplots()
        ax.bar(df_top["Word"], df_top["TF-IDF Score"])
        plt.xticks(rotation=45)
        st.pyplot(fig)

    elif option == "Word2Vec Embedding":
        st.subheader("Word2Vec Embedding Representation")

        cleaned_text = regex_clean_text(text)
        sentences = sent_tokenize(cleaned_text)

        tokenized_sentences = [word_tokenize(sent) for sent in sentences]

        tokenized_sentences = [sent for sent in tokenized_sentences if len(sent) > 0]

        if len(tokenized_sentences) == 0:
            st.warning("Not enough text to generate Word2Vec embeddings.")
            st.stop()

        model = Word2Vec(
            sentences=tokenized_sentences,
            vector_size=50,
            window=5,
            min_count=1,
            workers=1
        )
        words = list(model.wv.index_to_key)
        vectors = [model.wv[word] for word in words]

        df_vectors = pd.DataFrame(vectors)
        df_vectors.insert(0, "Word", words)

        st.markdown("### Word2Vec Embedding Vectors (First 10 dimensions shown)")
        st.dataframe(df_vectors.iloc[:, :11], use_container_width=True)

        st.info(f"Word2Vec trained successfully | Vector size: {model.vector_size} dimensions")
