# 3.9 NLP: Jupyter Notebook Suggestions for Instructors & Learners

This document provides a structure and design philosophy for four Jupyter notebooks that cover the lesson.md content with interactive "Pause and Think" moments, improved inline comments, and "Try It Yourself" challenges.

---

## Notebook 1: Introduction & Preprocessing

### Overview
**Title:** "Customer Support Tickets: Cleaning & Preparing Text"  
**Scenario:** You work at a customer service company with messy support tickets. This notebook guides you through preprocessing, turning raw text into a clean, analysable form.

### Suggested Cell Structure

**Cell 1: Scenario & Context**
```markdown
# Customer Support Tickets: Text Preprocessing in Action

## Scenario
You've just been hired at "HelpCorp Support Services". Your task: automatically sort 50,000 support tickets by topic (billing, technical, account issues, etc.) before the team routes them to specialists.

Problem: Raw support tickets are messy. Customers use:
- CAPS LOCK FOR EMPHASIS!!!
- Multiple punctuation marks???
- Slang and abbreviations (pls, thx, asap)
- Special characters :-) XD
- Typos and grammar errors

Before you can train any machine learning model, you must clean this text. This notebook walks you through the complete preprocessing pipeline.

## What You'll Learn
- Tokenisation: splitting text into meaningful units
- Normalisation: lowercasing, removing special characters
- Stopword removal: filtering out common, low-information words
- Lemmatisation: reducing words to their root form (study, studying, studied → study)

By the end, you'll understand how to transform garbage-in into signal-rich data.
```

**Cell 2: Load Libraries & Sample Data**
```python
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd
import string

# Download required NLTK data (run once)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Sample support tickets
tickets = [
    "The PRODUCT is AMAZING!!! Arrived in 2 days. 10/10 would recommend :)",
    "Terrible quality. DO NOT BUY!!! Broke after 1 week. WASTE OF MONEY!!!",
    "Not bad... decent product for the price. Could be better though.",
    "Love it!!! Best purchase ever. Highly recommend to everyone!!!",
    "Meh. It's okay. Nothing special but does the job I guess..."
]

print("Sample support tickets (raw, unprocessed):\n")
for i, ticket in enumerate(tickets, 1):
    print(f"{i}. {ticket}\n")
```

**Cell 3: Pause and Think — Before Preprocessing**
```markdown
## Pause and Think 🤔

Look at the raw tickets above. Imagine you had to sort them by topic manually.

**Question 1:** If you were counting word frequencies to understand what topics appear most, which words would dominate? (Hint: think about common words like "the", "a", "is", "and")

**Question 2:** How would you distinguish between a genuinely positive review ("Love it!!!") and a negative review that uses similar punctuation ("Hate it!!!")? What information matters?

Take 2 minutes to write down your thoughts before scrolling to the sample answers.

---

**Sample Answers:**

**Q1:** Stopwords like "the", "a", "is", "in", "and" would dominate because they appear in almost every sentence. They're not informative about ticket topics. You'd want to remove them and look at meaningful words like "product", "broken", "billing", "account".

**Q2:** You'd look at the actual words: "love" (positive), "hate" (negative). Punctuation alone is noise. Preprocessing should lowercase and standardize so both "LOVE!!!" and "love" are treated the same.

This is exactly why preprocessing matters. Let's build it.
```

**Cell 4: Step 1 — Tokenisation with Comments**
```python
# ============================================================
# STEP 1: TOKENISATION
# ============================================================
# Goal: Split text into individual words (tokens)
# 
# Why: Machines work with lists, not strings. We need each word
# as a separate item so we can process them.
# 
# Example:
#   Input:  "I love cats"
#   Output: ["I", "love", "cats"]
# ============================================================

def tokenise_text(text):
    """
    Tokenise text using NLTK's word_tokenize.
    
    Args:
        text (str): Raw text to tokenise
    
    Returns:
        list: List of tokens (words, punctuation, numbers)
    """
    return word_tokenize(text)

# Test on first ticket
sample_ticket = tickets[0]
print(f"Original: {sample_ticket}\n")

tokens = tokenise_text(sample_ticket)
print(f"Tokenised ({len(tokens)} tokens):")
print(tokens)
```

**Cell 5: Step 2 — Lowercasing with Comments**
```python
# ============================================================
# STEP 2: LOWERCASING
# ============================================================
# Goal: Convert all characters to lowercase
# 
# Why: "The", "the", and "THE" are the same word. Machines
# treat them as different unless we standardize.
# 
# Impact: Reduce vocabulary size, combine variant spellings
# ============================================================

tokens_lower = [token.lower() for token in tokens]

print("After lowercasing:")
print(tokens_lower)
print("\nNotice: 'The' → 'the', 'AMAZING' → 'amazing', 'PRODUCT' → 'product'")
```

**Cell 6: Step 3 — Remove Punctuation & Special Characters**
```python
# ============================================================
# STEP 3: REMOVE PUNCTUATION & SPECIAL CHARACTERS
# ============================================================
# Goal: Strip symbols like !, ?, :), numbers, etc.
# 
# Why: Punctuation rarely carries semantic meaning for ML.
# It's noise that adds to feature space without adding signal.
# 
# Trade-off: We lose emphasis information (!!!) but gain
# simpler features that generalise better.
# ============================================================

tokens_clean = [token for token in tokens_lower if token.isalnum()]

print("After removing punctuation & special chars:")
print(tokens_clean)
print(f"\nTokens before: {len(tokens_lower)}")
print(f"Tokens after:  {len(tokens_clean)}")
print(f"Removed {len(tokens_lower) - len(tokens_clean)} punctuation/special char tokens")
```

**Cell 7: Step 4 — Remove Stopwords**
```python
# ============================================================
# STEP 4: REMOVE STOPWORDS
# ============================================================
# Goal: Filter out extremely common words
# 
# What are stopwords?
#   Articles: "a", "an", "the"
#   Prepositions: "in", "on", "at", "to"
#   Pronouns: "i", "you", "he", "she"
#   Verbs: "is", "are", "be"
#   Conjunctions: "and", "or", "but"
# 
# Why remove them?
#   - They appear in ~99% of documents
#   - They carry minimal information about document topic/sentiment
#   - Removing them reduces feature space (faster, simpler models)
# 
# Trade-off: Loss of linguistic nuance, but often OK for text classification
# ============================================================

stop_words = set(stopwords.words('english'))
print(f"English stopwords library contains {len(stop_words)} words")
print(f"Sample stopwords: {list(stop_words)[:20]}")

tokens_no_stop = [token for token in tokens_clean if token not in stop_words]

print(f"\nAfter removing stopwords:")
print(tokens_no_stop)
print(f"\nTokens before: {len(tokens_clean)}")
print(f"Tokens after:  {len(tokens_no_stop)}")
print(f"Removed {len(tokens_clean) - len(tokens_no_stop)} stopwords")
```

**Cell 8: Step 5 — Lemmatisation with Comments**
```python
# ============================================================
# STEP 5: LEMMATISATION
# ============================================================
# Goal: Reduce words to their root (lemma)
# 
# Examples:
#   "studying" → "study"
#   "studies" → "study"
#   "studied" → "study"
#   "walking" → "walk"
#   "cats" → "cat"
# 
# Why lemmatise?
#   - "study", "studying", "studies" are semantically the same
#   - Treating them separately wastes data and model capacity
#   - Reduces feature space
#   - Improves generalisation
# 
# How it works:
#   - Uses a dictionary to find the base form
#   - More accurate than stemming (which just chops off endings)
#   - Slower than stemming, but preserves real words
# 
# Compare to stemming:
#   Stemming: "studying" → "studi" (not a word, crude)
#   Lemmatisation: "studying" → "study" (real word, accurate)
# ============================================================

lemmatizer = WordNetLemmatizer()
tokens_lemma = [lemmatizer.lemmatize(token) for token in tokens_no_stop]

print("After lemmatisation:")
print(tokens_lemma)

# Show the transformation for clarity
print("\nToken transformations (lemmatisation):")
for orig, lemma in zip(tokens_no_stop, tokens_lemma):
    if orig != lemma:
        print(f"  {orig} → {lemma}")
    else:
        print(f"  {orig} (unchanged)")
```

**Cell 9: Complete Pipeline Function**
```python
def preprocess_support_ticket(text):
    """
    Complete preprocessing pipeline for a support ticket.
    
    Pipeline:
    1. Tokenise
    2. Lowercase
    3. Remove punctuation & special chars
    4. Remove stopwords
    5. Lemmatise
    
    Args:
        text (str): Raw support ticket text
    
    Returns:
        list: Cleaned tokens ready for ML
    """
    # 1. Tokenise
    tokens = word_tokenize(text)
    
    # 2. Lowercase
    tokens = [token.lower() for token in tokens]
    
    # 3. Remove non-alphanumeric
    tokens = [token for token in tokens if token.isalnum()]
    
    # 4. Remove stopwords
    tokens = [token for token in tokens if token not in stopwords.words('english')]
    
    # 5. Lemmatise
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    
    return tokens

# Test the complete pipeline on all tickets
print("Complete preprocessing pipeline:")
print("=" * 60)
for i, ticket in enumerate(tickets, 1):
    processed = preprocess_support_ticket(ticket)
    print(f"\nTicket {i}:")
    print(f"  Before: {ticket}")
    print(f"  After:  {' '.join(processed)}")
```

**Cell 10: Try It Yourself — Custom Preprocessing**
```markdown
## Try It Yourself 🔧

Support tickets in your domain might have special tokens you want to handle differently.

For example, if you run a tech support company, you might want to:
- Preserve product codes (e.g., "SKU-12345")
- Treat brand names specially (e.g., "iPhone" vs "iphone")
- Keep technical terms (e.g., "API", "SDK")

### Challenge 1: Add a custom preprocessing step

Modify the `preprocess_support_ticket` function to:
1. Remove URLs (many support tickets link to error pages)
2. Remove email addresses
3. Preserve hashtags (they might indicate sentiment or topic: #BugReport, #FeatureRequest)

Hints:
- Use `re` module for regex patterns
- URL pattern: `https?://[^\s]+` (simplified)
- Email pattern: `\S+@\S+\.\S+`
- Hashtag: `#\w+`

Try applying your custom version to a ticket with URLs or emails:

```python
test_ticket_with_urls = "Issue with login! See https://help.company.com/login for details. Contact support@company.com #BugReport"
# Your modified function should remove URLs, keep the email flag or remove it, preserve #BugReport
```

### Challenge 2: Domain-specific stopwords

Create a custom stopword list for your domain. Example: in a movie review dataset, the word "film" might appear in every review (like a stopword), even though it's not in NLTK's stopwords list.

```python
custom_stopwords = stopwords.words('english').copy()
custom_stopwords.extend(['film', 'movie', 'watch'])  # Add domain-specific words

# Modify your preprocessing function to use custom_stopwords instead of the default
```

Take 15 minutes to implement one challenge. Share your code in discussion!
```

**Cell 11: Summary & Key Takeaways**
```markdown
## Summary: What You've Learned

You've now implemented a complete text preprocessing pipeline:

1. **Tokenisation** — Split text into words
   - Computers work with lists, not strings
   - NLTK's word_tokenize handles English well

2. **Lowercasing** — Standardise case
   - "The" and "the" are the same word
   - Reduces feature space

3. **Remove punctuation** — Strip noise
   - Punctuation carries minimal semantic info for most NLP tasks
   - Trade-off: lose emphasis, gain simplicity

4. **Remove stopwords** — Filter common words
   - "the", "is", "and" appear everywhere, tell you nothing about topic
   - Safe to remove for text classification tasks
   - Risky for sentiment analysis (remove "not" and you flip meaning!)

5. **Lemmatisation** — Reduce to root forms
   - "study", "studied", "studying" are the same concept
   - More accurate than stemming
   - Reduces redundancy

## Rule of Thumb: When to Skip Steps

- **Skip lowercasing?** Only if CAPS matter (e.g., acronyms: API, SDK)
- **Skip stopword removal?** For sentiment analysis, NER, where negations matter
- **Use stemming instead of lemmatisation?** Only if speed is critical and accuracy is acceptable

## Next Steps

You now know how to clean text. In the next notebook, we'll vectorise it (turn words into numbers) so machine learning models can work with it.
```

---

## Notebook 2: Text Normalisation — Stemming vs Lemmatisation

### Overview
**Title:** "Stemming vs Lemmatisation: When Does Each Matter?"  
**Scenario:** You're comparing two text preprocessing approaches for different tasks (search engine vs sentiment analysis). This notebook shows the trade-offs.

### Key Cells

**Pause and Think — Before Comparison**
```markdown
## Pause and Think 🤔

Before looking at the code, think about these questions:

1. A search engine for legal documents searches for "contracts". Should it return results with "contracting", "contracted", "contractor"? Why or why not?

2. A sentiment analyser reads "This product is amazing. I love it." It removes stopwords but keeps verbs. What happens to the sentiment if you aggressively stem verbs?

Take 2 minutes to write your reasoning before scrolling.

---

**Sample Answers:**

1. **Yes, it should return them.** All variants of "contract" refer to legal agreements. A user searching for "contracts" likely wants to see "contracting" and "contractor" too (contractor = party to a contract). Stemming/lemmatising helps here.

2. **Stemming could hurt.** Aggressive stemming might reduce "love" and "lovely" to "lov", and "amazing" and "amaze" to "amaz". The sentiment is preserved in these cases, but in edge cases like "dislike" → "dislik" and "disliked" → "dislik", you keep sentiment. However, if stemming reduces "not" → "not" but "nothing" → "noth", you could lose negations. Lemmatisation is safer.
```

**Comparison Table**
```python
# Create a comparison of stemming vs lemmatisation

from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

words_to_test = [
    "run", "running", "runs", "runner",
    "study", "studies", "studying", "student",
    "good", "better", "best",
    "contract", "contracting", "contractor",
    "love", "lovely", "loving",
    "happily", "happiness", "happy",
    "easily", "easy",
    "argument", "argue", "argued"
]

# Build comparison table
results = []
for word in words_to_test:
    stem = stemmer.stem(word)
    lemma = lemmatizer.lemmatize(word)  # May need POS tag for best results
    
    # Note: lemmatizer works better with POS tags, e.g.,
    # lemmatizer.lemmatize("running", pos="v")  → "run"
    
    results.append({
        'Word': word,
        'Stemmed': stem,
        'Lemmatised': lemma,
        'Same?': stem == lemma
    })

import pandas as pd
comparison_df = pd.DataFrame(results)
print(comparison_df.to_string(index=False))
```

**Improved Comments on Decision Tree**
```python
# When to use stemming vs lemmatisation

def choose_normalization(task):
    """
    Decision helper: choose stemming or lemmatisation based on your task.
    
    Args:
        task (str): Your NLP task
    
    Returns:
        str: "stemming", "lemmatisation", or "consider both"
    """
    
    # STEMMING is better for:
    # - Search engines (speed matters, accuracy less critical)
    # - Information retrieval (matching variants is the goal)
    # - Large datasets (noise from over-aggressive stemming averages out)
    # - When you don't have a dictionary (languages without good lemma databases)
    
    stemming_tasks = [
        "search_engine",
        "information_retrieval",
        "document_indexing",
        "topic_modeling_at_scale"
    ]
    
    # LEMMATISATION is better for:
    # - Sentiment analysis (preserve meaning, "not good" is different from "good")
    # - NER (need actual words, not morphological fragments)
    # - Text classification (word meaning matters for distinguishing classes)
    # - When interpretability matters (want real words, not "studi")
    
    lemmatization_tasks = [
        "sentiment_analysis",
        "named_entity_recognition",
        "text_classification",
        "question_answering",
        "machine_translation"
    ]
    
    if task in stemming_tasks:
        return "stemming"
    elif task in lemmatization_tasks:
        return "lemmatisation"
    else:
        return "consider both and compare on your data"

# Test
for task in ["search_engine", "sentiment_analysis", "clustering"]:
    recommendation = choose_normalization(task)
    print(f"{task}: {recommendation}")
```

**Try It Yourself — Apply Both and Compare**
```python
# Try It Yourself 🔧
# 
# Apply both stemming and lemmatisation to 5 real sentences.
# Which produces more sensible results for your task?

test_sentences = [
    "The students are studying contracts for their legal studies.",
    "I absolutely love this product. The quality is amazing!",
    "She argued that arguing about this is pointless.",
    "Running is easier than walked yesterday.",
    "The restaurant's service was terrible. I'll never go there again."
]

print("=" * 80)
print("STEMMING vs LEMMATISATION: Side-by-side comparison")
print("=" * 80)

for i, sentence in enumerate(test_sentences, 1):
    tokens = word_tokenize(sentence.lower())
    tokens = [t for t in tokens if t.isalnum()]
    
    stemmed = [stemmer.stem(t) for t in tokens]
    lemmatized = [lemmatizer.lemmatize(t) for t in tokens]
    
    print(f"\nSentence {i}:")
    print(f"  Original:      {' '.join(tokens)}")
    print(f"  Stemmed:       {' '.join(stemmed)}")
    print(f"  Lemmatised:    {' '.join(lemmatized)}")
    
    # Ask: which looks better?
    print(f"  Question: Which is more readable? Which preserves meaning better?")
```

---

## Notebook 3: Language Modelling & Vector Space Models (TF-IDF)

### Overview
**Title:** "Document Search: From Bag of Words to TF-IDF"  
**Scenario:** Build a document search engine for a corpus of articles. Understand why TF-IDF ranks documents better than raw word counts.

### Key Cells

**Pause and Think — Before TF-IDF**
```markdown
## Pause and Think 🤔

Imagine you have 3 documents:

**Doc 1:** "Machine learning is great. I love machine learning."
**Doc 2:** "Deep learning is fun. Deep learning powers AI."
**Doc 3:** "Machine learning algorithms work well."

You search for: "machine learning"

**Question 1:** If you count word frequencies, which document has the most "machine learning" tokens? Is that the most relevant result?

**Question 2:** The word "is" appears in all three documents. Should a document with the most "is" tokens rank highest in search? Why not?

**Question 3:** What if "machine learning" is very rare in the corpus but appears in Doc 1? Should that boost Doc 1's ranking compared to other documents?

Take 2 minutes to think through these before scrolling.

---

**Sample Answers:**

1. **Doc 1** has "machine" twice and "learning" twice. But all docs are about related topics. The question is: is frequency the right metric? Or does relevance to YOUR specific query matter more?

2. **Absolutely not.** "is" is a stopword that appears everywhere. A document with many "is" tokens isn't more about "machine learning" — it's just longer or has more verbose structure. You want to weight unique, informative words higher.

3. **Yes!** If "machine learning" is rare in the corpus but appears in Doc 1, that's a strong signal that Doc 1 is specifically about ML. This is exactly what TF-IDF captures with the IDF (Inverse Document Frequency) component.
```

**Build TF-IDF Matrix with Comments**
```python
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import numpy as np

# Sample corpus (documents about different topics)
documents = [
    "machine learning is great machine learning",
    "deep learning is fun deep learning powers",
    "machine learning algorithms work well",
    "programming languages Python Java",
    "data science combines statistics programming"
]

# Create TF-IDF vectoriser
# 
# Parameters explained:
# - lowercase=True: Convert all text to lowercase before processing
# - stop_words='english': Remove English stopwords automatically
# - max_features=50: Keep only the 50 most important words
# - min_df=1: Include words that appear in at least 1 document (no filtering)
# - max_df=1.0: Include words that appear in up to 100% of documents
#
# These parameters let you control sparsity and focus
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words='english',
    max_features=50
)

# Fit and transform documents
tfidf_matrix = vectorizer.fit_transform(documents)

print(f"TF-IDF Matrix shape: {tfidf_matrix.shape}")
print(f"  {tfidf_matrix.shape[0]} documents")
print(f"  {tfidf_matrix.shape[1]} features (unique words)")

# Get vocabulary
vocabulary = vectorizer.get_feature_names_out()
print(f"\nVocabulary (first 10 words): {list(vocabulary[:10])}")

# Inspect TF-IDF scores for key words
# 
# IDF scores tell you how rare/common a word is:
# - Low IDF (~0): Word appears in many documents (not informative)
# - High IDF: Word appears in few documents (very informative)
#
idf_scores = vectorizer.idf_
print("\nIDF scores for key words:")
for word, idf in zip(vocabulary, idf_scores):
    print(f"  {word}: {idf:.3f}")
```

**Try It Yourself — Change Query, Watch Results Change**
```python
# Try It Yourself 🔧
#
# Modify the query below and re-run the cell.
# Watch how the ranked results change.
# This teaches you how TF-IDF weighs different words.

def search_documents(query, vectorizer, tfidf_matrix, documents, top_k=3):
    """
    Search documents using TF-IDF similarity.
    
    Args:
        query: Search query string
        vectorizer: Fitted TF-IDF vectorizer
        tfidf_matrix: Pre-computed TF-IDF matrix
        documents: List of original document texts
        top_k: Return top K results
    
    Returns:
        List of (document_index, similarity_score) tuples
    """
    from sklearn.metrics.pairwise import cosine_similarity
    
    # Vectorise query
    query_vector = vectorizer.transform([query])
    
    # Compute similarity to all documents
    similarities = cosine_similarity(query_vector, tfidf_matrix)[0]
    
    # Rank by similarity
    ranked_indices = np.argsort(similarities)[::-1][:top_k]
    
    return [(idx, similarities[idx]) for idx in ranked_indices]

# Test queries
queries = [
    "machine learning",      # Common term, appears in many docs
    "deep learning",         # Specific variant
    "Python programming",    # Different topic
    "machine",               # Single word, partial
]

for query in queries:
    print(f"\n{'='*60}")
    print(f"Query: '{query}'")
    print(f"{'='*60}")
    
    results = search_documents(query, vectorizer, tfidf_matrix, documents, top_k=3)
    
    for rank, (idx, sim) in enumerate(results, 1):
        print(f"{rank}. (Doc {idx}) Similarity: {sim:.3f}")
        print(f"   \"{documents[idx][:50]}...\"")
    
    print("\nWhy did these rank this way? Which words matched the query?")
    print("Higher similarity = more matching words + higher TF-IDF weights for those words")
```

---

## Notebook 4: Word Embeddings & Text Classification

### Overview
**Title:** "From Words to Vectors: Embeddings & Semantic Similarity"  
**Scenario:** Compare word frequencies, TF-IDF, and word embeddings on a job matching task. See why embeddings understand meaning better.

### Key Cells

**Pause and Think — Before Vector Arithmetic**
```markdown
## Pause and Think 🤔

This is a famous analogy in word embeddings:

**king - man + woman ≈ queen**

This means:
- Take the vector for "king"
- Subtract the vector for "man"
- Add the vector for "woman"
- The result is close to the vector for "queen"

**Question 1:** Why would this work? What dimension of the vector space represents "gender"?

**Question 2:** Predict what these might produce:
- Paris - France + Germany ≈ ?
- doctor - man + woman ≈ ?
- good - bad + evil ≈ ?

**Question 3:** Can you think of an analogy that might NOT work? Why not?

Take 3 minutes. There are no wrong answers, just reasoning to explore.

---

**Sample Answers:**

1. **The gender dimension:** In text where "king" appears near male pronouns and "queen" near female pronouns, embeddings learn a "gender" direction in vector space. Subtracting "man" removes the male direction; adding "woman" applies the female direction.

2. **Expected results:**
   - Paris - France + Germany ≈ **Berlin** (capital cities)
   - doctor - man + woman ≈ **doctor or nurse** (gender bias in data?)
   - good - bad + evil ≈ **righteous or moral** (maybe?)

3. **Might not work:**
   - "dog - tail + wings ≈ ?" (what's a dog without a tail but with wings? No common analogy)
   - "table - wood + plastic ≈ ?" (analogy assumes compositionality, but "table" and "plastic" don't have a clean relationship)
   
   Embeddings work best when analogies reflect actual linguistic patterns in training data.
```

**Visualise Attention on Different Sentences**
```python
# Try It Yourself 🔧
#
# Using pre-trained embeddings (or trained from your data),
# find 5 word pairs that are close in vector space.
# For each pair, explain WHY they're semantically similar.

from gensim.models import Word2Vec
import numpy as np

# Example: Train Word2Vec on a small corpus
# (In practice, you'd use pre-trained models like Google News vectors)

sample_sentences = [
    "machine learning algorithms learn from data",
    "deep learning neural networks learn patterns",
    "data science extracts insights from data",
    "supervised learning uses labelled data",
    "unsupervised learning discovers hidden patterns",
]

# Train Word2Vec
model = Word2Vec(
    sentences=[s.split() for s in sample_sentences],
    vector_size=50,
    window=3,
    min_count=1,
    epochs=50
)

# Find similar words
print("Words similar to 'learning':")
for word, similarity in model.wv.most_similar('learning', topn=5):
    print(f"  {word}: {similarity:.3f}")

print("\nWords similar to 'data':")
for word, similarity in model.wv.most_similar('data', topn=5):
    print(f"  {word}: {similarity:.3f}")

print("\n\nTry It Yourself:")
print("1. Modify the sentences above to your domain")
print("2. Train the model")
print("3. Find 5 word pairs that are close in vector space")
print("4. For each pair, explain why they're similar")
print("\nExample:")
print("  Pair 1: 'learning' and 'patterns' (similarity 0.87)")
print("  Why: Both appear in contexts about discovering/understanding. Common collocations.")
```

**Improved Comments on Embedding-Based Classification**
```python
# ============================================================
# TEXT CLASSIFICATION WITH EMBEDDINGS
# ============================================================
#
# Pipeline:
# 1. Embed each word using pre-trained word2vec
# 2. Aggregate word vectors into a document vector
#    (mean pooling: average all word vectors)
# 3. Feed document vector into a classifier
#    (logistic regression, SVM, neural net, etc.)
#
# Advantages over TF-IDF:
# - Captures semantic meaning (king/queen, man/woman)
# - Generalizes to unseen words (synonyms are close in space)
# - Word order implicitly captured in learned representations
#
# Disadvantages:
# - Requires pre-trained model or large dataset to train
# - Slower than TF-IDF vectorisation
# - Less interpretable (what does each dimension mean?)
#
# ============================================================

from gensim.models import KeyedVectors
from sklearn.linear_model import LogisticRegression

def embed_text(text, model):
    """
    Embed a piece of text using pre-trained word embeddings.
    
    Strategy: Mean pooling
    - Convert each word to its embedding vector
    - Average all vectors to get a document-level vector
    
    Args:
        text (str): Text to embed (lowercase, tokenised)
        model: KeyedVectors model (pre-trained word2vec or similar)
    
    Returns:
        np.ndarray: Single embedding vector for the document
    """
    words = text.lower().split()
    vectors = []
    
    for word in words:
        if word in model:  # Only use words the model knows
            vectors.append(model[word])
    
    if not vectors:
        # Handle case where no words are in the model
        # Return zero vector of correct dimensionality
        return np.zeros(model.vector_size)
    
    # Mean pooling: average all word vectors
    return np.mean(vectors, axis=0)

# Example classification:
# Job matching task: given a job description, classify related skills

training_jobs = [
    ("python programming experience data analysis", "data_science"),
    ("javascript react frontend development", "frontend"),
    ("machine learning tensorflow neural networks", "data_science"),
    ("html css web design", "frontend"),
]

X_train = np.array([embed_text(text, model) for text, _ in training_jobs])
y_train = np.array([label for _, label in training_jobs])

clf = LogisticRegression()
clf.fit(X_train, y_train)

# Predict on new job description
new_job = "python machine learning deep learning"
X_new = np.array([embed_text(new_job, model)])
prediction = clf.predict(X_new)
confidence = clf.predict_proba(X_new)[0]

print(f"Job: '{new_job}'")
print(f"Predicted: {prediction[0]}")
print(f"Confidence: {confidence}")
```

---

## General Tips for All Notebooks

1. **Every cell should be runnable independently** (set up all imports and data in first cell, or at start of each cell if needed)
2. **Add visualisations** where helpful (confusion matrix, bar charts, t-SNE projections of embeddings)
3. **Pause and Think** sections encourage reflection before code
4. **Try It Yourself** sections give hands-on challenges, not all marked with solutions
5. **Comments explain the "why"**, not just the "what" — help learners build intuition
6. **Include failure cases** — show when a technique doesn't work and why
7. **Make cells print informative output** — show before/after, comparisons, etc.

These notebooks transform lesson.md theory into interactive, exploratory learning.
