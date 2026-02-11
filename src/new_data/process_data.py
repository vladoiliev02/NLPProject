import os
import glob
import re

import contractions
import ast
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from langdetect import detect

import nltk
from nltk import word_tokenize, pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

def preprocess_reviews(df):
    # print count of all reviews and number of reviews for each rating as well as percentage
    print(f"Total reviews: {len(df)}")
    for i in range(0, 6):
        count = (df["rating_review"] == i).sum()
        print(f"Reviews with rating {i} {count} ({count / len(df) * 100:.2f}%)")

    # Ensure rating is integer
    df["rating_review"] = df["rating_review"].astype(int)

    # Create binary label
    df["label"] = (df["rating_review"] > 3).astype(int)

    # Combine title + review text
    df["processed_text"] = (
        df["title_review"].fillna("").astype(str) + " " +
        df["review_full"].fillna("").astype(str)
    )

    return df[["label", "processed_text"]]

def balance_binary_dataset(df, positive_ratio=1.0):
    # Separate classes
    negative_df = df[df["label"] == 0]
    positive_df = df[df["label"] == 1]

    n_negative = len(negative_df)
    n_positive_desired = int(n_negative * positive_ratio)

    print(f"Negative samples: {n_negative}")
    print(f"Positive before downsampling: {len(positive_df)}")
    print(f"Positive target after downsampling: {n_positive_desired}")

    # Downsample positive class
    positive_downsampled = positive_df.sample(
        n=n_positive_desired,
        random_state=42
    )

    # Concatenate back together
    balanced_df = pd.concat([negative_df, positive_downsampled]).sample(
        frac=1, random_state=42
    )

    print("Balanced dataset size:", len(balanced_df))
    return balanced_df
     

def detect_language(text):
    try:
        return detect(text)
    except:
        return "unknown"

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
    df = pd.read_csv("combined_reviews.csv")
    final_df = preprocess_reviews(df)

    print("Saving combined dataset to ./processed_reviews.csv ...")
    final_df.to_csv("./processed_reviews.csv", index=False)

    df = pd.read_csv("processed_reviews.csv")
    balanced_df = balance_binary_dataset(df, positive_ratio=1.0)
    balanced_df.to_csv("./processed_reviews.csv", index=False)

    for i in range(2):
        class_count = (balanced_df["label"] == i).sum()
        print(f"Class {i} count in balanced dataset: {class_count}")

    lematize_data("./processed_reviews.csv", "./english_lemmatized_reviews.csv")

    print("Done! Combined dataset is ready.")
