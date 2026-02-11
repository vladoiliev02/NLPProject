import ast
import re
import contractions
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from langdetect import detect


import nltk
from nltk import word_tokenize, pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

def parse_ratings(r):
    if not isinstance(r, str):
        return {}
    try:
        return ast.literal_eval(r)
    except:
        return {}
    
def map_rating(r):
    if r <= 3:
        return 0
    elif r > 3:
        return 1
        
def detect_language(text):
    try:
        return detect(text)
    except:
        return "unknown"

def nltk_pos_to_wordnet(pos_tag):
    if pos_tag.startswith("J"):
        return wordnet.ADJ
    elif pos_tag.startswith("V"):
        return wordnet.VERB
    elif pos_tag.startswith("N"):
        return wordnet.NOUN
    elif pos_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN

def remove_contractions(text):
    expanded_words = []
    for word in text.split():
        try:
            expanded_words.append(contractions.fix(word))
        except Exception:
            print(f"Error expanding contraction for word: {word}")
            expanded_words.append(word)
    return " ".join(expanded_words)

def lemmatize_text(text):
    if not isinstance(text, str):
        return ""
    
    lang = detect_language(text)
    if lang != "en":
        return ""
    
    text = re.sub(r"\s+", " ", text).strip()
    text = remove_contractions(text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    
    lemmatizer = WordNetLemmatizer()
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)
    lemmas = []

    for word, pos in tagged:
        wn_pos = nltk_pos_to_wordnet(pos)
        lemma = lemmatizer.lemmatize(word, wn_pos)
        if lemma.isalpha():
            lemmas.append(lemma.lower())

    return " ".join(lemmas)

def parse_ratings_combine_text(input_path, output_path):
    print("Loading data...")
    df = pd.read_csv(input_path)
    
    print("Parsing ratings...")
    df["ratings_dict"] = df["ratings"].apply(parse_ratings)
    df["overall_rating"] = df["ratings_dict"].apply(lambda d: d.get("overall", np.nan))
    df = df.dropna(subset=["overall_rating"])

    for i in range(0, 6):
        count = (df["overall_rating"] == i).sum()
        print(f"Reviews with rating {i} {count} ({count / len(df) * 100:.2f}%)")

    print("Creating labels...")
    df["label"] = df["overall_rating"].apply(map_rating)

    for i in range(0, 2):
        count = (df["label"] == i).sum()
        print(f"Reviews with label {i} {count} ({count / len(df) * 100:.2f}%)")

    print("Preparing text data...")
    df["processed_text"] = (
        df["title"].fillna("").astype(str) + " " +
        df["text"].fillna("").astype(str)
    )

    df = df[["label", "processed_text"]]
    print(f"Saving processed data to {output_path}...")
    df.to_csv(output_path, index=False)

def extract_english_reviews(input_path, output_path):
    print("Loading data...")
    df = pd.read_csv(input_path)
    print(f"Detecting languages of {len(df)} reviews (using parallel processing)...")
    
    with ProcessPoolExecutor() as executor:
        df["lang"] = list(tqdm(executor.map(detect_language, df["processed_text"]), total=len(df)))

    df = df[df["lang"] == "en"]
    print(f"English reviews remaining: {len(df)}")
    
    print(f"Saving English-only reviews to {output_path}...")
    df = df[["label", "processed_text"]]
    df.to_csv(output_path, index=False)

def lematize_data(input_path, output_path):
    nltk.download("punkt")
    nltk.download("averaged_perceptron_tagger")
    nltk.download("wordnet")
    nltk.download("omw-1.4")
    
    print("Loading English reviews...")
    df = pd.read_csv(input_path)

    print(f"Lemmatizing {len(df)} reviews using NLTK (parallel)...")

    with ProcessPoolExecutor() as executor:
        df["lemmatized_text"] = list(tqdm(
            executor.map(lemmatize_text, df["processed_text"]),
            total=len(df)
        ))

    print(f"Saving lemmatized reviews to {output_path}...")
    df = df[["label", "lemmatized_text"]]
    df = df[df["lemmatized_text"].str.strip() != ""]
    df = df.rename(columns={"lemmatized_text": "processed_text"})
    df.to_csv(output_path, index=False)

if __name__ == "__main__":
    parse_ratings_combine_text("../../data/reviews.csv", "./processed_reviews.csv")
    # extract_english_reviews("./processed_reviews.csv", "./english_reviews.csv")
    lematize_data("./processed_reviews.csv", "./english_lemmatized_reviews.csv")
