# 3.9 NLP: Three-Tier Practice — Build Your Skills

This section offers three levels of hands-on practice. Start with Tier 1, progress to higher tiers as you build confidence.

---

## TIER 1 (Guided) — Preprocessing & Word Frequency Analysis

**Difficulty:** Beginner-friendly with detailed guidance  
**Time:** 60–90 minutes  
**Outcome:** Clean dataset and visualisations

### Objective

You have a raw dataset of product reviews (messy, with caps, punctuation, slang). Your task: build a complete preprocessing pipeline, then visualise word frequencies before and after cleaning.

### Dataset

Create a file `reviews.csv` with this sample data (or use your own):

```csv
review
"The PRODUCT is AMAZING!!! Arrived in 2 days. 10/10 would recommend :)"
"Terrible quality. DO NOT BUY!!! Broke after 1 week. WASTE OF MONEY!!!"
"Not bad... decent product for the price. Could be better though."
"Love it!!! Best purchase ever. Highly recommend to everyone!!!"
"Meh. It's okay. Nothing special but does the job I guess..."
"ABSOLUTE GARBAGE. Worst product I've ever bought. RETURN IT IMMEDIATELY."
"Pretty good! Fast shipping. Very satisfied with my purchase."
"Works as advertised. Happy with it. Will buy again."
"Expected better quality for this price. Disappointed."
"Excellent! Exceeded my expectations. 5 stars, would buy again!"
```

### Step 1: Load and Explore

```python
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter

# Load data
df = pd.read_csv('reviews.csv')
print(f"Loaded {len(df)} reviews")
print("\nFirst review:")
print(df['review'].iloc[0])
```

### Step 2: Build the Preprocessing Function

```python
def preprocess_text(text):
    """
    Preprocess a single text string through the complete pipeline.
    Returns: list of cleaned tokens
    """
    
    # Step 1: Tokenise
    tokens = word_tokenize(text)
    
    # Step 2: Lowercase
    tokens = [token.lower() for token in tokens]
    
    # Step 3: Remove punctuation and non-alphanumeric characters
    import string
    tokens = [token for token in tokens if token.isalnum()]
    
    # Step 4: Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [token for token in tokens if token not in stop_words]
    
    # Step 5: Stemming
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(token) for token in tokens]
    
    return tokens

# Test on one review
sample_review = df['review'].iloc[0]
print("Original review:")
print(sample_review)
print("\nProcessed tokens:")
processed = preprocess_text(sample_review)
print(processed)
```

### Step 3: Apply to All Reviews

```python
# Preprocess all reviews
df['processed_tokens'] = df['review'].apply(preprocess_text)

# Convert back to string for later use
df['processed_text'] = df['processed_tokens'].apply(lambda tokens: ' '.join(tokens))

print("Preprocessing complete!")
print("\nBefore and after for first review:")
print("BEFORE:", df['review'].iloc[0])
print("AFTER:", df['processed_text'].iloc[0])
```

### Step 4: Word Frequency — Before Cleaning

```python
# Collect all words from original reviews
all_words_before = []
for review in df['review']:
    tokens = word_tokenize(review.lower())
    all_words_before.extend(tokens)

# Count frequencies
freq_before = Counter(all_words_before)

# Get top 20 most common words (before cleaning)
top_20_before = freq_before.most_common(20)
print("Top 20 words BEFORE cleaning:")
for word, count in top_20_before:
    print(f"  {word}: {count}")
```

### Step 5: Word Frequency — After Cleaning

```python
# Collect all tokens from processed reviews
all_words_after = []
for tokens in df['processed_tokens']:
    all_words_after.extend(tokens)

# Count frequencies
freq_after = Counter(all_words_after)

# Get top 20 most common words (after cleaning)
top_20_after = freq_after.most_common(20)
print("\nTop 20 words AFTER cleaning:")
for word, count in top_20_after:
    print(f"  {word}: {count}")
```

### Step 6: Visualise Word Frequencies

```python
# Bar chart: Top 15 words before and after
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Before cleaning
words_before, counts_before = zip(*freq_before.most_common(15))
axes[0].barh(words_before, counts_before, color='steelblue')
axes[0].set_xlabel('Frequency')
axes[0].set_title('Top 15 Words BEFORE Cleaning')
axes[0].invert_yaxis()

# After cleaning
words_after, counts_after = zip(*freq_after.most_common(15))
axes[1].barh(words_after, counts_after, color='darkgreen')
axes[1].set_xlabel('Frequency')
axes[1].set_title('Top 15 Words AFTER Cleaning')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig('word_frequencies.png', dpi=100, bbox_inches='tight')
plt.show()

print("Bar chart saved as 'word_frequencies.png'")
```

### Step 7: Word Cloud Visualisations

```python
# Word cloud from processed text (after cleaning)
processed_text_all = ' '.join(df['processed_text'])

wordcloud = WordCloud(width=800, height=400, background_color='white').generate(processed_text_all)

fig, ax = plt.subplots(figsize=(10, 6))
ax.imshow(wordcloud, interpolation='bilinear')
ax.axis('off')
ax.set_title('Word Cloud of Cleaned Reviews')
plt.tight_layout()
plt.savefig('wordcloud_cleaned.png', dpi=100, bbox_inches='tight')
plt.show()

print("Word cloud saved as 'wordcloud_cleaned.png'")
```

### Step 8: Analysis & Insights

Answer these questions:

1. **What words dominated before cleaning?** (Likely: punctuation, stopwords like "the", "a", "is")
2. **What words dominate after cleaning?** (Likely: sentiment-bearing words like "amazing", "terrible", "good")
3. **Which step had the biggest impact?** (Removing stopwords typically has the largest effect)
4. **Are the top words useful for sentiment analysis?** (Yes — "amazing", "terrible", "good", "love" are sentiment indicators)

---

## TIER 2 (Partial) — TF-IDF Document Search

**Difficulty:** Intermediate — some code is provided, some blanked  
**Time:** 90–120 minutes  
**Outcome:** Working document search engine with top-3 results

### Objective

You have a corpus of articles (or documents). Build a TF-IDF search engine: given a query, return the 3 most similar documents by cosine similarity.

### Dataset

Create a file `articles.csv`:

```csv
id,title,content
1,"Machine Learning Basics","Machine learning is a subset of artificial intelligence. It focuses on training algorithms..."
2,"Deep Learning Explained","Deep learning uses neural networks with multiple layers. It powers modern AI..."
3,"Natural Language Processing","NLP helps computers understand human language. It's used in chatbots and translation..."
4,"Computer Vision","Computer vision enables machines to interpret visual information from images and video..."
5,"Data Science Fundamentals","Data science combines statistics, programming, and domain knowledge to extract insights..."
```

(Use your own corpus if available.)

### Step 1: Load Libraries & Data

```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load articles
df = pd.read_csv('articles.csv')
print(f"Loaded {len(df)} articles")
print(df.head())
```

### Step 2: Build TF-IDF Vectoriser

```python
# Create TF-IDF vectoriser
vectoriser = TfidfVectorizer(
    lowercase=True,
    stop_words='english',
    max_features=100
)

# BLANK: Fit the vectoriser on the document contents and create the TF-IDF matrix
# Hint: Use vectoriser.fit_transform(df['content'])
# Your code here:
# tfidf_matrix = ...

print(f"Created TF-IDF matrix with shape {tfidf_matrix.shape}")
print(f"  {tfidf_matrix.shape[0]} documents")
print(f"  {tfidf_matrix.shape[1]} features (words)")
```

### Step 3: Implement Search Function

```python
def search_documents(query, vectoriser, tfidf_matrix, df, top_k=3):
    """
    Search for documents similar to the query.
    
    Args:
        query: Search query string
        vectoriser: Fitted TfidfVectorizer
        tfidf_matrix: Pre-computed TF-IDF matrix for corpus
        df: DataFrame with document metadata
        top_k: Number of top results to return
    
    Returns:
        DataFrame with top_k most similar documents, sorted by similarity
    """
    
    # BLANK: Vectorise the query using the fitted vectoriser
    # Hint: Use vectoriser.transform([query])
    # Your code here:
    # query_vector = ...
    
    # BLANK: Compute cosine similarity between query and all documents
    # Hint: Use cosine_similarity(query_vector, tfidf_matrix)
    # Your code here:
    # similarities = ...
    
    # Flatten similarities array and get indices of top_k most similar
    similarities = similarities[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    # Build results dataframe
    results = df.iloc[top_indices].copy()
    results['similarity'] = similarities[top_indices]
    
    return results.reset_index(drop=True)
```

### Step 4: Test the Search

```python
# Test queries
test_queries = [
    "neural networks and deep learning",
    "how computers understand text",
    "data analysis and insights"
]

for query in test_queries:
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print(f"{'='*60}")
    
    results = search_documents(query, vectoriser, tfidf_matrix, df, top_k=3)
    
    for idx, row in results.iterrows():
        print(f"\n{idx+1}. {row['title']}")
        print(f"   Similarity: {row['similarity']:.3f}")
        print(f"   Content preview: {row['content'][:100]}...")
```

### Step 5: Qualitative Evaluation

Run the search for the test queries above. For each query, ask:

1. **Are the top 3 results relevant?** Do they actually match the query's intent?
2. **Is the ranking sensible?** Does the top result seem more relevant than the 3rd?
3. **What would improve the results?** (e.g., stemming, removing certain words, adjusting vectoriser parameters)

Document your observations:

```
Query: "neural networks and deep learning"
Result 1: Deep Learning Explained (sim=0.85) ✓ Highly relevant
Result 2: Machine Learning Basics (sim=0.62) ✓ Related but broader
Result 3: Computer Vision (sim=0.41) ✗ Not as relevant

Observation: The ranking makes sense. Top result is most specific.
```

---

## TIER 3 (Open Challenge) — Sentiment Classification

**Difficulty:** Advanced — you design and implement the full pipeline  
**Time:** 120–180 minutes  
**Outcome:** Working sentiment classifier with evaluation metrics

### Objective

Build a sentiment classifier for movie reviews (positive/negative). You choose:
- Preprocessing approach
- Vectorisation method (TF-IDF, Word2Vec, or other)
- Classification algorithm (logistic regression, SVM, random forest, etc.)
- Evaluation metrics

### Dataset

Use a public dataset like:
- [Movie Reviews (Pang & Lee)](http://www.cs.cornell.edu/people/pabo/movie-review-data/)
- [IMDb reviews](https://ai.stanford.edu/~amaas/data/sentiment/)
- Or create your own with 50+ movie reviews

### Steps

1. **Load and explore** the dataset. What's the class distribution (positive vs negative)?

2. **Preprocess** the reviews using techniques from Tier 1 (or your own approach).

3. **Vectorise** the reviews. Choose one:
   - TF-IDF (classical approach)
   - Word2Vec embeddings (better semantic understanding)
   - Character n-grams (handles typos)

4. **Split data** into train (70%) and test (30%).

5. **Train a classifier**. Options:
   ```python
   from sklearn.linear_model import LogisticRegression
   from sklearn.svm import SVC
   from sklearn.ensemble import RandomForestClassifier
   
   # Pick one and train on vectorised training data
   clf = LogisticRegression()
   clf.fit(X_train, y_train)
   ```

6. **Evaluate** on test data. Report:
   - **Accuracy**: Overall correctness (not enough alone)
   - **Precision**: Of predicted positives, how many are actually positive?
   - **Recall**: Of actual positives, how many did we find?
   - **F1-Score**: Harmonic mean of precision and recall
   - **Confusion matrix**: See where errors occur

   ```python
   from sklearn.metrics import classification_report, confusion_matrix
   
   y_pred = clf.predict(X_test)
   print(classification_report(y_test, y_pred))
   print(confusion_matrix(y_test, y_pred))
   ```

7. **Interpret the confusion matrix**:
   ```
                   Predicted
                   Pos  Neg
   Actual  Pos     TP   FN
           Neg     FP   TN
   ```
   - TP (True Positive): Correctly classified positive reviews
   - FN (False Negative): Positive reviews misclassified as negative
   - FP (False Positive): Negative reviews misclassified as positive
   - TN (True Negative): Correctly classified negative reviews

   Write a short interpretation: "The model performs best at identifying positive reviews (high TP rate) but struggles with subtle negative reviews (high FN rate)."

8. **Optional challenge**: Try two different vectorisation methods and compare. Which performs better? Why?

### Rubric

- ✓ Data loaded and explored
- ✓ Preprocessing pipeline implemented
- ✓ Vectorisation applied
- ✓ Classifier trained and evaluated
- ✓ Metrics reported (accuracy, precision, recall, confusion matrix)
- ✓ Confusion matrix interpreted in plain English
- ✓ Reflection on model performance and potential improvements

---

## Choosing Your Tier

- **Tier 1**: You want guided practice with immediate success
- **Tier 2**: You're comfortable with some independence and want practical NLP skills
- **Tier 3**: You want a challenge and a portfolio-worthy project

You can do all three sequentially, or focus on one. **Recommended path for most learners: Tier 1 → Tier 2 → Tier 3.**

---

## Next Steps

- Completed Tier 1? Move to Tier 2.
- Completed Tier 2? Try Tier 3 or the assignment.md for a more applied scenario.
- Completed all? Collect your code and results — you've just built the foundations of real NLP systems!
