# Foundations of Modern NLP

**Session Time:** 120 minutes

---

## Table of Contents

1. What is Natural Language Processing?
2. Traditional Representations: Bag-of-Words & TF-IDF
3. The Embedding Revolution: Word2Vec to BERT
4. Lab: From Bag-of-Words to BERT (Comparative Analysis)
5. Real-World Considerations for Embedding Selection
6. Wrap-Up and Reflection
7. Resources

---

## Learning Objectives

By the end of this module, participants will be able to:

1. **Define** common NLP use cases (Sentiment Analysis, NER, Text Classification) and the core challenge of converting variable-length text into fixed-size numeric formats.
2. **Implement** traditional sparse representations using `CountVectorizer` and `TfidfVectorizer` to create baselines for text classification.
3. **Contrast** static embeddings (Word2Vec/GloVe) with modern contextual embeddings (BERT), explaining how the latter solves polysemy (words with multiple meanings).
4. **Execute** a comparative lab classifying customer reviews, measuring the performance leap from sparse vectors to dense BERT embeddings.
5. **Evaluate** the trade-offs between model complexity (latency, compute cost) and semantic understanding when choosing a representation method.

---

## Session Breakdown

| Segment | Topic | Duration (minutes) |
| :--- | :--- | :--- |
| 1 | The Challenge of Text & Traditional methods (BoW, TF-IDF) | 30 |
| 2 | The Embedding Revolution (Static vs. Contextual) | 30 |
| 3 | Lab: Bag-of-Words to BERT | 45 |
| 4 | Real-World Considerations & Wrap-Up | 15 |

---

## 1. What is Natural Language Processing?
Natural Language Processing (NLP) is a specialized field of computer science primarily concerned with designing and building applications and systems for facilitating the interaction between machines and the natural language of humans.


### NLP General Workflow 

```mermaid
flowchart TD
    A[1. Problem Definition & Business Understanding] --> B[2. Data Acquisition];
    B --> C(3. Text Preprocessing & Cleaning);
    
    subgraph C [3. Text Preprocessing & Cleaning]
        direction TB
        C1[Tokenization : splitting text into words/tokens]
        C2[Normalization : e.g., lowercasing, remove punctuation]
        C3[Stopword Removal : e.g., 'the', 'is', 'a']
        C4[Stemming / Lemmatization : reducing words to root form]
        C1 --> C2 --> C3 --> C4
    end

    C --> D(4. Feature Engineering / Text Representation);
    
    subgraph D [4. Feature Engineering / Text Representation]
        direction TB
        D1[Classical Methods : e.g., Bag-of-Words, TF-IDF]
        D2[Static Embeddings : e.g., Word2Vec, GloVe]
        D3[Contextual Embeddings : e.g., BERT, Transformers]
        D1 -.-> D2 -.-> D3
    end
    
    D --> E[5. Model Building & Training];
    E --> F[6. Model Evaluation];
    F --> G[7. Deployment & Monitoring];
    
    G --> H{Model Drift? / New Data?};
    H -- Yes --> B[2. Data Acquisition];
    H -- No --> G;
```

---
title: "Subfigures"
format: html
---

::::{#fig-intro-diagram layout-ncol=2}

:::{#fig-intro-1}
```{mermaid}
flowchart TD
  A[High-level behaviour] --> B[Low-level behaviour]
```
:::

:::{#fig-intro-2}
```{mermaid}
flowchart TD
  A[High-level behaviour] --> B[Low-level behaviour]
  C[Environment] -.-> A & B
```
:::

This is a caption.
::::




## 1. The Challenge of Unstructured Text (30 min)

* **The Core Problem:** Machine learning models require fixed-size numerical inputs, but human language is variable-length, messy, and highly contextual.
* **Traditional Approach 1: One-Hot Encoding:**
    * *Concept:* Every word in the vocabulary is a dimension. "Cat" = `[0, 0, 1, 0...]`.
    * *Limitation:* Massive sparsity. A 50k vocabulary means 50k-dimensional vectors that are 99.9% zeros. No semantic meaning (the vector for "cat" is orthogonal to "kitten").
* **Traditional Approach 2: Bag-of-Words (CountVectorizer):**
    * *Concept:* Represent a document by the frequency of its words. Discards grammar and order.
    * *Critique:* "Dog bites man" and "Man bites dog" have identical representations.
* **Traditional Approach 3: TF-IDF (Term Frequency-Inverse Document Frequency):**
    * *Improvement:* Weighs terms not just by how often they appear in *this* document (TF), but how *rare* they are across *all* documents (IDF).
    * *Why it works:* Common words like "the", "is", "and" get heavily penalized, letting unique, meaningful keywords shine.

## 2. The Embedding Revolution (30 min)

* **Moving to Dense Vectors (Embeddings):** Instead of sparse 50k-dimensional vectors, we use dense (e.g., 300-dimensional) vectors learned from reading massive amounts of text.
* **Static Embeddings (Word2Vec, GloVe):**
    * *Concept:* Words that appear in similar contexts get similar vectors.
    * *The Famous Example:* `Vector("King") - Vector("Man") + Vector("Woman") ≈ Vector("Queen")`.
    * *The Fatal Flaw (Polysemy):* The word "bank" has only *one* static vector, regardless of whether you mean a "financial bank" or a "river bank".
* **Contextual Embeddings (BERT & Transformers):**
    * *The Shift:* We no longer embed *words* in isolation; we embed *words in their specific sentence context*.
    * *Mechanism:* Transformers (discussed deeply in later modules) look at the entire sentence at once to determine the meaning of each word before assigning it a vector.
    * *"Bank" solved:* BERT generates completely different vectors for "bank" in "I visited the bank to deposit cash" vs "I sat on the river bank".

## 3. Lab: From Bag-of-Words to BERT (45 min)

**Objective:** Benchmarking text representation methods on a Sentiment Analysis task (e.g., IMDB Movie Reviews or Amazon Product Reviews).

**Phase 1: The Baseline (Scikit-Learn)**
1.  **Data Prep:** Load a subset of 5k reviews (balanced positive/negative).
2.  **Sparse Setup:** Use `sklearn.feature_extraction.text.CountVectorizer` to turn text into vectors.
3.  **Train:** Fit a simple `LogisticRegression` model.
4.  **Evaluate:** Record accuracy (likely ~80-85% on simple datasets).
5.  **Upgrade:** Swap `CountVectorizer` for `TfidfVectorizer`. Did accuracy improve? (Often slightly, by reducing noise from common words).

**Phase 2: Modern Embeddings (Sentence-Transformers)**
*Instead of training BERT from scratch (too slow for 120m), we will use pre-trained BERT specifically tuned to create good sentence-level embeddings.*

1.  **Library:** Install `sentence-transformers` (a high-level wrapper for Hugging Face).
2.  **Encode:**
    ```python
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2') # A fast, efficient BERT variant
    
    # This step might take 5-10 mins depending on hardware for 5k reviews
    X_train_bert = model.encode(train_reviews_list)
    X_test_bert = model.encode(test_reviews_list)
    ```
3.  **Train Classifier:** Feed these new dense 384-dimensional vectors into the *same* `LogisticRegression` used in Phase 1.
4.  **Compare:** The accuracy usually jumps significantly (e.g., to ~90%+) because the model now understands synonyms ("terrible" and "awful" have similar vectors) and context, which TF-IDF completely missed.

## 4. Real-World Considerations & Wrap-Up (15 min)

**Key Trade-offs Discussion:**
* **Latency:** TF-IDF can classify a document in microseconds. BERT might take 50-100ms per document on a CPU. Do you need real-time speed?
* **Compute Cost:** BERT approaches often require GPUs for reasonable training throughput.
* **Domain Specificity:** Generic BERT is great for general English. For complex legal contracts or highly technical medical documents, a domain-specific TF-IDF might sometimes outperform generic BERT unless you fine-tune it.

**Reflection Questions:**
1.  Why does TF-IDF sometimes fail on sarcasm? (e.g., "Great, my phone battery died again.")
2.  If you had to build a search engine for millions of documents quickly, would you start with BERT or TF-IDF? Why?

---

## 5. Resources

* [Scikit-Learn Text Feature Extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
* [The Illustrated Word2Vec (Jay Alammar)](https://jalammar.github.io/illustrated-word2vec/)
* [Sentence-Transformers Documentation](https://www.sbert.net/)