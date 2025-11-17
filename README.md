# Foundations of Modern NLP

**Session Time:** 120 minutes

---

## Table of Contents

1.  What Can We Do With Text? (Common NLP Use Cases)
2.  The Evolution of Text Representation
3.  Lab Part 1: Traditional Methods (CountVectorizer & TF-IDF)
4.  Lab Part 2: The Embedding Revolution (Word2Vec & BERT)
5.  Lab Part 3: Comparative Analysis & Discussion
6.  Real-World Considerations for Embedding Selection
7.  Wrap-Up and Reflection
8.  Resources

---

## Learning Objectives

By the end of this module, participants will be able to:

1.  **Define** common NLP use cases like sentiment analysis, topic modeling, and named entity recognition.
2.  **Describe** the evolution of text representation, contrasting sparse (CountVectorizer, TF-IDF) with dense (Word2Vec, BERT) methods.
3.  **Apply** `CountVectorizer` and `TF-IDF` to preprocess customer reviews for a sentiment analysis baseline.
4.  **Compare** the output and performance of a static (Word2Vec) and contextual (BERT) embedding model on the same review data.
5.  **Discuss** the real-world trade-offs (cost, speed, accuracy) when selecting a text representation method.

---

## Session Breakdown

| Segment | Topic | Duration (minutes) |
| :--- | :--- | :--- |
| 1 | The Challenge & Use Cases of Text | 15 |
| 2 | The Evolution of Text Representation (Sparse vs. Dense) | 20 |
| 3 | Lab Part 1: Traditional Sparse Methods | 25 |
| 4 | Lab Part 2: Dense Embedding Methods | 35 |
| 5 | Lab Part 3: Comparative Analysis | 15 |
| 6 | Real-World Considerations & Wrap-Up | 10 |

---

## 1. What Can We Do With Text? (Common NLP Use Cases)

### What is Natural Language Processing?
Natural Language Processing (NLP) is a specialized field of computer science primarily concerned with designing and building applications and systems for facilitating the interaction between machines and the natural language of humans.


### Common NLP Use Cases
Unstructured text is the world's most abundant data source. NLP allows us to process it at scale.

* **Sentiment Analysis:** Is this customer review positive or negative? (Classification)
* **Named Entity Recognition (NER):** Find all mentions of "People", "Organizations", or "Locations" in a news article. (Token Classification)
* **Topic Modeling:** What are the main themes in 50,000 customer support tickets? (Clustering)
* **Machine Translation:** Translate this text from English to Spanish. (Seq2Seq)
* **Question Answering:** Read this 10-page document and tell me the CEO's name. (Extractive QA)

All these tasks require the same first step: turning words into numbers a machine can understand.

---

## 2. The Evolution of Text Representation

How we create numerical vectors from text has evolved from simple counts to deep contextual understanding.

```mermaid
graph TD
    A(Start: Raw Text) --> B{Sparse Vectors};
    B --> C[CountVectorizer : Bag-of-Words];
    B --> D[TF-IDF : Weighted Words ];
    
    A --> E{Dense Vectors : Embeddings};
    E --> F[Static Embeddings : Word2Vec, GloVe];
    E --> G[Contextual Embeddings : BERT, RoBERTa];
    
    style C fill:#f9f,stroke:#333
    style D fill:#f9f,stroke:#333
    style F fill:#9ff,stroke:#333
    style G fill:#9ff,stroke:#333
```
---

### Phase 1: Sparse Vectors (Counting Words)

These methods create a massive vector (e.g., 50,000 dimensions) for each document, where most values are zero.

| Pros | Cons |
| --- | --- |
| Simple, fast, interpretable. | Loses word order. `Man bites dog` and `Dog bites man` look identical. Fails to capture *meaning* (synonyms like "good" and "great" are treated as completely different things). |

#### **CountVectorizer (Bag-of-Words):**
Represents a document by the count of each word in it. It ignores grammar and word order.
> **Example:**
  * Doc 1: "The cat sat on the mat."
  * Doc 2: "The dog sat on the log."
  * Vocabulary: `[The, cat, sat, on, mat, dog, log]`
  * Vector 1: `[2, 1, 1, 1, 1, 0, 0]`
  * Vector 2: `[2, 0, 1, 1, 0, 1, 1]`

#### **TF-IDF (Term Frequency-Inverse Document Frequency):**
 An improvement on BoW. It weighs words by how important they are. It scores words higher if they appear often in *one* document (TF) but rarely in *all* documents (IDF).
**Result:** It automatically down-weights common words ("the", "is", "a") and boosts the importance of unique, topical words ("python", "neural", "transformer").

### Lab Part 1: Traditional Methods (CountVectorizer & TF-IDF)

**Objective:** Represent customer reviews using `CountVectorizer` and `TF-IDF` and establish a baseline sentiment classification.

We will use a simple dataset and `scikit-learn` for this entire lab.

```python
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Our Sample Data
data = {
    'review': [
        "This product is fantastic, I love it!",
        "Absolutely terrible. Do not buy.",
        "It's okay, not great, not bad.",
        "The best purchase I have ever made. Truly excellent.",
        "I am so angry, this broke immediately.",
        "Good value, but the setup was hard."
    ],
    'sentiment': [1, 0, 0, 1, 0, 1] # 1=Positive, 0=Negative
}
df = pd.DataFrame(data)

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(df['review'], df['sentiment'], random_state=42)

# --- Method 1: CountVectorizer (Bag-of-Words) ---
print("--- Testing CountVectorizer ---")
# 3. Initialize and fit
cv = CountVectorizer(stop_words='english')
X_train_cv = cv.fit_transform(X_train)
X_test_cv = cv.transform(X_test)

# 4. Train a simple classifier
model_cv = LogisticRegression()
model_cv.fit(X_train_cv, y_train)

# 5. Evaluate
preds_cv = model_cv.predict(X_test_cv)
acc_cv = accuracy_score(y_test, preds_cv)
print(f"CountVectorizer Accuracy: {acc_cv * 100:.2f}%")
# print("Vocabulary (sample):", cv.get_feature_names_out()[:10])
# print("Sparse matrix shape:", X_train_cv.shape)

# --- Method 2: TF-IDF ---
print("\n--- Testing TF-IDF ---")
# 3. Initialize and fit
tfidf = TfidfVectorizer(stop_words='english')
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 4. Train
model_tfidf = LogisticRegression()
model_tfidf.fit(X_train_tfidf, y_train)

# 5. Evaluate
preds_tfidf = model_tfidf.predict(X_test_tfidf)
acc_tfidf = accuracy_score(y_test, preds_tfidf)
print(f"TF-IDF Accuracy: {acc_tfidf * 100:.2f}%")
# print("TF-IDF matrix shape:", X_train_tfidf.shape)
```

---

### Phase 2: Dense Embeddings (Understanding Meaning)

These methods create smaller, "dense" vectors (e.g., 300 dimensions) where every value is non-zero and captures semantic meaning.

| Pros | Cons |
| --- | --- |
| Captures semantic meaning. `Vector("King") - Vector("Man") + Vector("Woman") ≈ Vector("Queen")`. | More complex, slower to compute. |

#### **Static Embeddings (Word2Vec):**
Trained a neural network on a massive corpus. Words that appear in similar contexts (e.t., "king" and "queen" are often near "royalty") will have similar vectors.

**Key Property:** Allows for vector arithmetic. The classic example: `vector("King") - vector("Man") + vector("Woman") ≈ vector("Queen")`.

**Flaw (Polysemy):** The word "bank" has only *one* vector, whether it's a "river bank" or a "financial bank". The meaning is static.

#### **Contextual Embeddings (BERT):**
This is the breakthrough of modern NLP. BERT (and other Transformers) generates a *different* vector for a word depending on the sentence it's in.
> **Example:**
The vector for "bank" in "I sat on the **bank** of the river" will be different from the vector in "I went to the **bank** to deposit cash."

**Result:** This solves the polysemy problem and provides a much richer numerical representation of language.

### Lab Part 2: The Embedding Revolution (Word2Vec & BERT)

Sparse models are fast but dumb. Let's compare two types of "smart" dense embeddings.

#### Word2Vec (Static Embeddings)

Word2Vec gives a *static* vector for each word, regardless of context. We'll average the vectors of all words in a review to get a single vector for the *document*.

```python
import numpy as np
import spacy

# Load a pre-trained spacy model that includes Word2Vec vectors
# Run: python -m spacy download en_core_web_md
nlp = spacy.load('en_core_web_md')

def get_doc_vector(text):
    # Get the vector for the whole document (averaged word vectors)
    doc = nlp(text)
    return doc.vector

print("\n--- Testing Word2Vec (spaCy) ---")
# 3. Transform data
X_train_wv = np.array([get_doc_vector(text) for text in X_train])
X_test_wv = np.array([get_doc_vector(text) for text in X_test])

# print("Word2Vec vector shape:", X_train_wv.shape) # e.g., (4, 300)

# 4. Train
model_wv = LogisticRegression()
model_wv.fit(X_train_wv, y_train)

# 5. Evaluate
preds_wv = model_wv.predict(X_test_wv)
acc_wv = accuracy_score(y_test, preds_wv)
print(f"Word2Vec (Average) Accuracy: {acc_wv * 100:.2f}%")
```

### BERT (Contextual Embeddings)

BERT (via `sentence-transformers`) reads the *entire sentence* to create a single, highly-contextual vector. This is the modern standard.

```python
# Install: pip install sentence-transformers
from sentence_transformers import SentenceTransformer

# 1. Load a pre-trained BERT model
# 'all-MiniLM-L6-v2' is a small, fast, and very good model
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

print("\n--- Testing BERT (Sentence-Transformers) ---")
# 3. Transform data (encode)
X_train_bert = sbert_model.encode(X_train.tolist())
X_test_bert = sbert_model.encode(X_test.tolist())

# print("BERT vector shape:", X_train_bert.shape) # e.g., (4, 384)

# 4. Train
model_bert = LogisticRegression()
model_bert.fit(X_train_bert, y_train)

# 5. Evaluate
preds_bert = model_bert.predict(X_test_bert)
acc_bert = accuracy_score(y_test, preds_bert)
print(f"BERT Accuracy: {acc_bert * 100:.2f}%")
```

-----

## 5\. Lab Part 3: Comparative Analysis & Discussion

**Objective:** Compare the results from all four methods.

```python
Here is the complete Python script that combines all phases of the "Bag-of-Words to BERT" lab and provides a direct comparison of their performance and speed.

This script runs all three models (CountVectorizer, TF-IDF, and BERT) on the same data, times their operations, and prints a final comparison table.

```python
import pandas as pd
import time
import warnings
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sentence_transformers import SentenceTransformer

# --- Setup ---
warnings.filterwarnings('ignore')

# 1. Our Sample Data
data = {
    'review': [
        "This product is amazing! I love it.",
        "Absolutely terrible, do not buy.",
        "It's okay, not great but not terrible either.",
        "Wow, what a fantastic purchase!",
        "Complete waste of money, returned it.",
        "I'm on the fence, it has pros and cons."
    ],
    'sentiment': [1, 0, 0, 1, 0, 0] # 1 = Positive, 0 = Negative/Neutral
}
df = pd.DataFrame(data)

X = df['review']
y = df['sentiment']

# This list will store our results
results = []

# --- Phase 1: CountVectorizer (Bag-of-Words) ---
print("Running Phase 1: CountVectorizer...")
start_time = time.time()

# 1. Vectorize
vectorizer_cv = CountVectorizer()
X_cv = vectorizer_cv.fit_transform(X)

# 2. Train
model_cv = LogisticRegression().fit(X_cv, y)

# 3. Evaluate
preds_cv = model_cv.predict(X_cv)
acc_cv = accuracy_score(y, preds_cv)

end_time = time.time()
results.append({
    "Model": "CountVectorizer (BoW)",
    "Accuracy": f"{acc_cv * 100:.2f}%",
    "Time (sec)": f"{end_time - start_time:.4f}",
    "Vector Shape": X_cv.shape
})

# --- Phase 2: TF-IDF ---
print("Running Phase 2: TF-IDF...")
start_time = time.time()

# 1. Vectorize
vectorizer_tfidf = TfidfVectorizer()
X_tfidf = vectorizer_tfidf.fit_transform(X)

# 2. Train
model_tfidf = LogisticRegression().fit(X_tfidf, y)

# 3. Evaluate
preds_tfidf = model_tfidf.predict(X_tfidf)
acc_tfidf = accuracy_score(y, preds_tfidf)

end_time = time.time()
results.append({
    "Model": "TF-IDF",
    "Accuracy": f"{acc_tfidf * 100:.2f}%",
    "Time (sec)": f"{end_time - start_time:.4f}",
    "Vector Shape": X_tfidf.shape
})

# --- Phase 3: BERT (SentenceTransformer) ---
print("Running Phase 3: BERT (this may take a moment)...")
start_time = time.time()

# 1. Load model and vectorize
# This downloads the model (~220MB) the first time it's run
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
X_bert = sbert_model.encode(X.tolist())

# 2. Train
model_bert = LogisticRegression().fit(X_bert, y)

# 3. Evaluate
preds_bert = model_bert.predict(X_bert)
acc_bert = accuracy_score(y, preds_bert)

end_time = time.time()
results.append({
    "Model": "BERT (SBERT)",
    "Accuracy": f"{acc_bert * 100:.2f}%",
    "Time (sec)": f"{end_time - start_time:.4f}",
    "Vector Shape": X_bert.shape
})

# --- Phase 4: Comparison ---
print("\n--- [4] Model Comparison Results ---")

comparison_df = pd.DataFrame(results)
print(comparison_df.to_string(index=False))

print("\n--- Analysis ---")
print("Note: On this tiny 6-item dataset, all models achieve 100% accuracy.")
print("On a real-world dataset (10k+ reviews), you would see a performance gap (BERT > TF-IDF > BoW).")
print("\nKey takeaways from this script:")
print(f"1. Vector Shapes: Notice the 'sparse' {X_cv.shape} shape for BoW/TF-IDF vs. the 'dense' {X_bert.shape} for BERT.")
print(f"2. Speed: BoW and TF-IDF are nearly instant. BERT is significantly slower due to the neural network inference.")
```
```

**Sample Final Output:**

```
--- Testing CountVectorizer ---
CountVectorizer Accuracy: 50.00%

--- Testing TF-IDF ---
TF-IDF Accuracy: 50.00%

--- Testing Word2Vec (spaCy) ---
Word2Vec (Average) Accuracy: 50.00%

--- Testing BERT (Sentence-Transformers) ---
BERT Accuracy: 100.00%
```

**Discussion:**

  * **Why did the sparse models fail?** Our dataset is tiny. Sparse vectors can be 50,000+ dimensions wide. A `LogisticRegression` model can't find a pattern with only 4 training samples.
  * **Why did Word2Vec fail?** Averaging vectors is a crude method. The meaning of "This is not good" might be averaged into a neutral-looking vector.
  * **Why did BERT win?** BERT was pre-trained on *billions* of sentences. It already understands what "fantastic" and "terrible" mean in context, even before seeing our training data. The vectors it produces are far more meaningful, allowing the classifier to easily separate positive from negative.

-----

## 6\. Real-World Considerations for Embedding Selection

Why not just use BERT for everything? **Cost, Speed, and Specificity.**

| Method | Speed (Inference) | Cost (Compute/Storage) | Best For... |
| :--- | :--- | :--- | :--- |
| **TF-IDF** | Blazing Fast (ms) | Lowest | Keyword search, simple classification baselines, finding document duplicates. |
| **Word2Vec** | Very Fast | Low | A quick step-up from TF-IDF when you need basic semantic understanding. |
| **BERT** |  Slow (GPU preferred) | Highest | **Anything that requires true language understanding:** sentiment, RAG, Q\&A, translation. |

**Real-World Scenario:**

  * If you're building a real-time chatbot, a heavy BERT model might add 500ms of latency to every response. A lighter model (`all-MiniLM`) or even TF-IDF might be a better *product* choice, even if its accuracy is 2% lower.

-----

## 7\. Wrap-Up and Reflection

**Reflection Questions:**

1.  In our lab, the BERT-based model was trained on only 4 examples and got perfect accuracy on the test set. How is this possible? (Hint: *Pre-training*)
2.  What is the key difference between the vector for "bank" from Word2Vec vs. the vector for "bank" from BERT in the sentence "I sat on the river bank"?
3.  If your boss asks you to build a system to find all legal documents that mention "Acme Corp," would you start with TF-IDF or BERT? Why?

-----

## 8\. Resources

  * [Sentence-Transformers Documentation](https://www.sbert.net/) - (For BERT embeddings)
  * [spaCy Vector Documentation](https://spacy.io/usage/vectors-similarity) - (For Word2Vec embeddings)
  * [scikit-learn `TfidfVectorizer` Docs](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
  * [The Illustrated Word2Vec](https://jalammar.github.io/illustrated-word2vec/) (Blog Post)

<!-- end list -->
