# 3.9 Natural Language Processing (NLP) — Understanding and Processing Human Language

## Why This Matters: The Autocorrect Analogy

Every time you type a message on your phone, autocorrect learns from your writing style. Here's what it does behind the scenes:

1. **Tokenisation**: It breaks your past messages into individual words
2. **Statistical Modelling**: It builds a model of your word choices and patterns — what words you use together, which words you favour
3. **Prediction**: When you type "I love", it predicts the most likely next word based on patterns it learned — maybe "pizza" or "coding" depending on your history

This is the core of NLP: take raw human text (messy, ambiguous, context-dependent) and turn it into data that machines can understand and learn from. Instead of just storing text as strings, we extract patterns, meaning, and relationships.

---

## Course Overview: Four Parts in 3 Hours

This lesson covers:
- **Part 1** (40 min): NLP Fundamentals & Preprocessing — why NLP is hard, and how to prepare text
- **Part 2** (30 min): Text Normalisation — stemming vs lemmatisation, Named Entity Recognition
- **Part 3** (20 min): Language Modelling & Vector Space Models — n-grams, Bag of Words, TF-IDF
- **Part 4** (50 min): Word Embeddings & Text Classification — semantic similarity, building classifiers

---

# PART 1: NLP FUNDAMENTALS & PREPROCESSING (40 min)

## Why NLP Is Hard

Natural language is ambiguous, context-dependent, and vast. Here are three core challenges:

### Challenge 1: Syntactic Ambiguity

Consider the sentence: **"I saw the man with the telescope."**

Who has the telescope?
- The man? ("I saw [the man with the telescope]")
- Me? ("I saw [the man] [with the telescope]")

Humans resolve this using context and world knowledge. Machines must learn these patterns.

### Challenge 2: Semantic Ambiguity

The word **"bank"** has multiple meanings:
- A financial institution ("I went to the bank to withdraw money")
- The side of a river ("We walked along the river bank")

Without context, it's impossible to know which meaning is intended.

### Challenge 3: Scale and Variability

English has roughly 500,000 words. Humans invent new words, use slang, make typos, abbreviate. A machine learning model must somehow generalise from finite training data to handle this vast, ever-changing landscape.

---

## Real-World Applications of NLP

Before diving into how to do NLP, let's see why you might build these systems:

1. **Spam Detection**: Classify emails as spam or not spam based on word patterns. Spammers use specific language ("urgent", "click now", "limited time")
2. **Sentiment Analysis**: Determine if a customer review is positive, negative, or neutral. Used by e-commerce sites, brands, and media companies
3. **Chatbots**: Understand user intent from questions and generate relevant responses. Powers customer support automation
4. **Document Search & Recommendation**: Find relevant documents from a corpus. Used in legal tech (finding similar case law), content platforms, and internal knowledge bases
5. **Named Entity Recognition**: Identify people, organisations, and locations in text. Used in news analysis, recruitment (finding candidate names), and information extraction

---

## The Preprocessing Pipeline: Preparing Raw Text

Before any machine learning can happen, raw text must be cleaned and standardised. Think of it like preparing ingredients before cooking — you wash vegetables, peel them, chop them into uniform sizes.

### The Five-Step Pipeline

```
Raw Text
   ↓
1. Tokenisation (split into words)
   ↓
2. Lowercasing (standardise case)
   ↓
3. Remove Punctuation & Special Characters
   ↓
4. Remove Stopwords (filter common words)
   ↓
5. Stemming or Lemmatisation (reduce to root form)
   ↓
Clean Text Ready for ML
```

Let's walk through each step with an example:

**Original text:**
```
"The PRODUCT is AMAZING!!! Arrived in 2 days. 10/10 would recommend :)"
```

### Step 1: Tokenisation

**What it does**: Split text into tokens (words, punctuation, numbers).

```python
from nltk.tokenize import word_tokenize
tokens = word_tokenize("The PRODUCT is AMAZING!!! Arrived in 2 days. 10/10 would recommend :)")
print(tokens)
# Output: ['The', 'PRODUCT', 'is', 'AMAZING', '!', '!', '!', 'Arrived', 'in', '2', 'days', '.', '10', '/', '10', 'would', 'recommend', ':)']
```

After tokenisation: 18 tokens (including punctuation and numbers as separate tokens).

### Step 2: Lowercasing

**What it does**: Convert all characters to lowercase so "The" and "the" are treated as the same word.

```python
tokens = [token.lower() for token in tokens]
# Output: ['the', 'product', 'is', 'amazing', '!', '!', '!', 'arrived', 'in', '2', 'days', '.', '10', '/', '10', 'would', 'recommend', ':)']
```

Why: Machine learning models treat "The" and "the" as completely different tokens otherwise, wasting data and learning capacity.

### Step 3: Remove Punctuation & Special Characters

**What it does**: Strip out symbols that don't carry word meaning.

```python
import string
tokens = [token for token in tokens if token not in string.punctuation]
# Output: ['the', 'product', 'is', 'amazing', 'arrived', 'in', '2', 'days', '10', '10', 'would', 'recommend']
```

Why: Punctuation rarely adds information to NLP models. It adds noise.

### Step 4: Remove Stopwords

**What it does**: Filter out very common words (the, a, is, in, etc.) that appear in almost every document and carry little information.

```python
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))
tokens = [token for token in tokens if token not in stop_words]
# Output: ['product', 'amazing', 'arrived', 'days', '10', '10', 'would', 'recommend']
```

Why: Stopwords are so common they drown out the signal. For sentiment analysis, "product" and "amazing" matter far more than "the" and "is".

**Important caveat**: For some tasks (like sentiment analysis), removing stopwords can hurt. The word "not" is a stopword, but "not good" has the opposite meaning of "good". We'll discuss this in studies.md.

### Step 5: Stemming or Lemmatisation

**What it does**: Reduce words to their root form so "running", "runs", and "ran" are all treated as the same word.

```python
from nltk.stem import PorterStemmer
stemmer = PorterStemmer()
tokens = [stemmer.stem(token) for token in tokens]
# Output: ['product', 'amaz', 'arriv', 'day', '10', '10', 'would', 'recommend']
```

Why: "running", "runs", "ran" have the same core meaning. Without stemming, they're three separate tokens, fragmenting the data.

**Final output after full pipeline:**
```
['product', 'amaz', 'arriv', 'day', '10', '10', 'would', 'recommend']
```

We went from 18 tokens (many redundant) to 8 meaningful tokens. The text is now standardised and ready for machine learning.

---

## The Preprocessing Analogy

Preprocessing is like preparing ingredients for cooking:
- **Raw text** = whole vegetables with skin, dirt, roots
- **Tokenisation** = cutting into manageable pieces
- **Lowercasing** = standardising size/shape (all carrots cut the same way)
- **Remove punctuation** = removing inedible parts (skin, cores)
- **Remove stopwords** = removing things you won't use (some herbs, water)
- **Stemming/lemmatisation** = chopping to uniform sizes so they cook evenly

The result is a consistent, clean ingredient list ready for the actual cooking (machine learning).

---

## Quick Check Questions — Part 1

**Question 1.1**: You're building a spam detector. One email says "CLICK NOW!!! LIMITED TIME!!!" and another says "click now limited time". After lowercasing, are these the same? After removing punctuation, are they the same?

**Sample Answer:**
Yes to both. Lowercasing converts "CLICK" and "click" to the same token. Removing punctuation strips the exclamation marks, making "CLICK NOW!!! LIMITED TIME!!!" become "CLICK NOW LIMITED TIME", which is identical to the second email after lowercasing. This is good — the spam detector sees them as the same message, even though the original formatting differed.

**Question 1.2**: A document contains: "running", "runs", "ran", "runner". A stemmer reduces these to "run". A lemmatiser might reduce them to "run" or keep "runner" separate. Which is more aggressive?

**Sample Answer:**
The stemmer is more aggressive. It treats all four as the same token. The lemmatiser is more conservative — "runner" (a noun meaning a person who runs) might be kept separate from "running" (a verb), depending on the lemmatiser's rules. Stemmers are crude but fast; lemmatisers are more nuanced but slower.

**Question 1.3**: You're building a system to find spam emails. Should you remove the word "not" as a stopword? Why or why not?

**Sample Answer:**
No, you should keep "not". Even though "not" is very common, it changes meaning: "not spam" vs "spam" are opposites. Removing "not" would hurt your model's ability to distinguish. For spam detection, the context around negations matters.

---

# PART 2: TEXT NORMALISATION (30 min)

## Stemming vs Lemmatisation: A Deeper Comparison

Part 1 introduced these two techniques. Let's dive deeper into when to use each.

### Stemming: The Aggressive Approach

A **stemmer** uses rules to chop off word endings (suffixes), regardless of whether the result is a real word.

**Example:**

```python
from nltk.stem import PorterStemmer
stemmer = PorterStemmer()

words = ["studies", "studying", "study", "studious"]
for word in words:
    print(f"{word} -> {stemmer.stem(word)}")

# Output:
# studies -> studi
# studying -> studi
# study -> studi
# studious -> studious (doesn't match the pattern)
```

**Characteristics:**
- Fast (simple rule-based)
- Crude (produces non-words like "studi")
- Aggressive (treats all forms as the same, even if semantically different)
- Deterministic (same word always produces same stem)

**Best for:**
- Search engines (speed is critical)
- When you have massive datasets (noise from aggressive stemming is averaged out)
- When precision isn't critical

### Lemmatisation: The Nuanced Approach

A **lemmatiser** uses a dictionary and part-of-speech tagging to return actual words.

**Example:**

```python
import spacy
nlp = spacy.load("en_core_web_sm")

words = ["studies", "studying", "study", "studious"]
for word in words:
    doc = nlp(word)
    for token in doc:
        print(f"{word} -> {token.lemma_}")

# Output:
# studies -> study
# studying -> study
# study -> study
# studious -> studious (keeps the adjective distinct)
```

**Characteristics:**
- Slower (requires dictionary lookup and POS tagging)
- Accurate (returns real words with correct meanings)
- Conservative (preserves semantic differences when they matter)
- Context-aware (same word might lemmatise differently in different contexts)

**Best for:**
- Sentiment analysis (where word meaning matters greatly)
- Text classification (where accuracy of features is important)
- Information extraction (where you need to match real words)

### Decision Tree: Which to Use?

```
Do you care about preserving word meaning?
  ├─ YES (sentiment, classification, Q&A) → Use Lemmatisation
  └─ NO (search, speed-critical) → Use Stemming

Do you have massive amounts of data?
  ├─ YES → Stemming often works fine (noise averages out)
  └─ NO → Lemmatisation is safer (preserves signal)
```

---

## Named Entity Recognition (NER)

**Named Entity Recognition** is the task of identifying and labelling proper nouns in text: people, organisations, locations, dates, monetary amounts.

**Example:**

```python
import spacy
nlp = spacy.load("en_core_web_sm")

text = "Apple was founded by Steve Jobs in Cupertino on April 1, 1976."
doc = nlp(text)

for ent in doc.ents:
    print(f"{ent.text} -> {ent.label_}")

# Output:
# Apple -> ORG (Organisation)
# Steve Jobs -> PERSON
# Cupertino -> GPE (Geo-Political Entity / Location)
# April 1, 1976 -> DATE
```

**Common entity types:**
- PERSON: People's names
- ORG: Company, organisation names
- GPE: Countries, cities, states
- PRODUCT: Products, services
- DATE: Dates and time expressions
- MONEY: Monetary values
- EVENT: Named events

**Real-world uses:**
- **News analysis**: Extract key people, organisations, and locations mentioned in articles
- **Resume parsing**: Automatically extract candidate names, companies they worked at, locations
- **Contract analysis**: Identify parties, dates, monetary amounts in legal documents
- **Relation extraction**: If you know "Steve Jobs" (PERSON) and "Apple" (ORG), you can infer Steve Jobs → works at → Apple

**Limitations of current NER:**

1. **Ambiguity**: "Washington" could be a person (George Washington) or a place (Washington, DC). Context helps but isn't always sufficient
2. **Domain shift**: NER models trained on news text don't work as well on tweets or technical documents. Different domains have different entity distributions
3. **Boundary detection**: "New York Times" — is it three entities or one? The model must learn correct boundaries
4. **New entities**: Models can't recognize brand-new companies or people. They only know what they've seen in training data

---

## Quick Check Questions — Part 2

**Question 2.1**: For a sentiment analysis model on movie reviews, would you use stemming or lemmatisation? Give one example of a case where stemming would hurt your model.

**Sample Answer:**
Lemmatisation. Example: "not good" is very different from "good", but aggressive stemming might aggressively process both. More directly: in stemming, "loved" and "love" both might reduce to "lov", which is fine. But "studies" (plural noun) and "study" (verb) convey different meanings sometimes, and stemming strips this. Lemmatisation preserves the distinction when it matters semantically. For sentiment, this nuance matters.

**Question 2.2**: You're building an NER system for customer support tickets. A ticket says "I ordered a MacBook Pro last Tuesday from Apple online." What entities should the system identify, and why does this matter?

**Sample Answer:**
Entities: "MacBook Pro" (PRODUCT), "last Tuesday" (DATE), "Apple" (ORG). Why it matters: A support team can auto-route the ticket based on product (MacBook issues → hardware team), flag if the order is recent (return eligibility), and verify the retailer. Without NER, this requires manual reading. NER automates this routing.

---

# PART 3: LANGUAGE MODELLING & VECTOR SPACE MODELS (20 min)

## N-Gram Language Models: Predicting the Next Word

An **n-gram language model** predicts the next word based on the previous n-1 words. It's how your phone's keyboard completes sentences.

### Intuition: Completion

**Unigram** (1-gram): Predict based on nothing — just the overall frequency of words in English. "the" is the most common word, so always predict "the"? No, that's useless.

**Bigram** (2-gram): Predict based on the previous word.
- "I'd like a cup of ___" → The word "coffee" is very likely. The word "elephant" is unlikely.
- The model learned that "cup of" is often followed by "coffee", "tea", "water" — common beverages.

**Trigram** (3-gram): Predict based on the previous two words.
- "I'd like a" → More context. Maybe the next word is "cup", but could also be "moment" or "slice".

**Higher n-grams**: Capture longer dependencies, but require exponentially more data to estimate accurately. With 500,000 English words, a 3-gram model has 500,000^3 = 125 trillion possible combinations. Most are never seen in training data.

### Mathematical View

Given history h = "I'd like a cup of", what's P(next word)?

```
P(coffee | I'd like a cup of) ≈ count("cup of coffee") / count("cup of")
```

If "cup of coffee" appears 500 times in 1 billion words and "cup of" appears 1000 times:
```
P(coffee | I'd like a cup of) ≈ 500 / 1000 = 0.5
```

The model predicts a 50% chance the next word is "coffee".

### Why This Matters

Language models were the foundation of modern NLP before deep learning. They:
- Powered early machine translation (choose word sequences that sound natural)
- Enabled spell checkers (predict likely words to correct misspellings)
- Formed the basis of speech recognition (predict likely sentences)
- Underpin modern large language models like GPT (which predict next tokens at scale)

---

## Bag of Words (BoW): Simplifying Text to a Vector

Rather than preserving word order, **Bag of Words** treats each document as an unordered collection of words.

### Example

**Document 1:** "I love cats. Cats are amazing."
**Document 2:** "I love dogs. Dogs are loyal."

**Vocabulary** (all unique words): ["I", "love", "cats", "are", "amazing", "dogs", "loyal"]

**Bag of Words vectors:**

| Word | Doc 1 | Doc 2 |
|------|-------|-------|
| I | 1 | 1 |
| love | 1 | 1 |
| cats | 2 | 0 |
| are | 1 | 1 |
| amazing | 1 | 0 |
| dogs | 0 | 2 |
| loyal | 0 | 1 |

**Doc 1 vector:** [1, 1, 2, 1, 1, 0, 0]
**Doc 2 vector:** [1, 1, 0, 1, 0, 2, 1]

### Pros and Cons

**Pros:**
- Simple and fast
- Works surprisingly well for many tasks
- Captures vocabulary differences between documents

**Cons:**
- Loses word order. "I love dogs" and "Dogs love me" have the same BoW representation
- Loses context. "Good movie" and "bad movie" both have the same words
- Doesn't weight words by importance. "the" (very common, low info) counts the same as "photosynthesis" (rare, high info)

---

## TF-IDF: Weighting by Uniqueness

**TF-IDF** (Term Frequency — Inverse Document Frequency) fixes BoW's weakness by weighting words by how unique they are.

### Intuition

Imagine a corpus of 1000 movie reviews:
- The word "the" appears in all 1000 reviews → low information (doesn't distinguish movies)
- The word "photosynthesis" appears in 1 review → high information (very distinctive)

TF-IDF scores the second word higher because it's more informative.

### Formula

```
TF-IDF(word, document) = TF(word, document) × IDF(word)

TF = (count of word in document) / (total words in document)
IDF = log(total documents / documents containing word)
```

### Example

**Corpus:** 3 documents
- Doc 1: "machine learning is great" (4 words)
- Doc 2: "deep learning is fun" (4 words)
- Doc 3: "machine learning algorithms work" (4 words)

**TF-IDF for "learning" in Doc 1:**
```
TF = 1/4 = 0.25
IDF = log(3 / 3) = log(1) = 0
TF-IDF = 0.25 × 0 = 0
```

"learning" appears in all docs, so IDF = 0, making TF-IDF = 0. It's not informative.

**TF-IDF for "great" in Doc 1:**
```
TF = 1/4 = 0.25
IDF = log(3 / 1) = log(3) ≈ 1.1
TF-IDF = 0.25 × 1.1 ≈ 0.27
```

"great" appears in only 1 document, so IDF is high, making TF-IDF high.

### Using TF-IDF for Document Search

**Scenario:** A law firm has 10,000 legal documents. An attorney searches for "contract enforcement mechanisms".

1. **Vectorise the query** with TF-IDF
2. **Vectorise all documents** in the corpus with TF-IDF
3. **Compute similarity** between query and all documents (cosine similarity)
4. **Rank documents** by similarity and return the top 5 most relevant

---

## Quick Check Questions — Part 3

**Question 3.1**: A bigram model learns that "cup of" is followed by "coffee" 500 times and "tea" 300 times. What's P(tea | cup of)? What's P(soup | cup of)?

**Sample Answer:**
```
P(tea | cup of) = 300 / (500 + 300) ≈ 0.375 (37.5%)
P(soup | cup of) = 0 / (500 + 300) = 0 (never seen in training data)
```

The model has never seen "cup of soup" in training, so it assigns probability 0. This is a major limitation of n-gram models — they're terrible at handling unseen combinations.

**Question 3.2**: In TF-IDF, the word "the" appears in 9,999 out of 10,000 documents. What's its IDF score? Is it high or low? Should it be in your top results?

**Sample Answer:**
```
IDF("the") = log(10,000 / 9,999) ≈ 0.0001
```

Very low. The word "the" is not informative because it appears everywhere. Documents with the highest TF-IDF scores for "the" will be ranked low. This is good — "the" shouldn't distinguish documents.

---

# PART 4: WORD EMBEDDINGS & TEXT CLASSIFICATION (50 min)

## Word2Vec: Words as Vectors in Semantic Space

**Word2Vec** is a technique that represents words as fixed-size vectors (typically 100–300 dimensions) in a way that captures semantic relationships.

### The Key Insight

Words with similar meanings end up close together in vector space. The distance between word vectors reflects semantic similarity.

### Example: Semantic Relationships

```
king - man + woman ≈ queen
```

This is literally true in the vector space. If we:
1. Start at the vector for "king"
2. Subtract the vector for "man"
3. Add the vector for "woman"
4. Find the nearest word vector to the result

We get "queen" (or something very close).

**Other examples:**
```
Paris - France + Germany ≈ Berlin
doctor - man + woman ≈ doctor (the gendered distinction isn't captured as strongly)
```

### How Word2Vec Works (High-Level Intuition)

Word2Vec uses a neural network to learn word vectors. The training task is simple: **predict the surrounding words**.

Given the sentence: "The cat sat on the mat", and looking at "cat":

**Skip-gram approach (predict context from word):**
```
Input: "cat"
Output: Predict "the" (before), "sat" (after), "on" (two words after)
```

The neural network learns word vectors such that "cat" vectors are close to vectors for words that often appear near "cat" — words like "dog", "kitten", "meow". It's trained on billions of words, so patterns emerge.

**Why this works:**
- "cat" and "dog" appear in similar contexts (near words like "pet", "animal", "furry")
- So their vectors are optimised to be similar
- "cat" and "car" appear in different contexts
- So their vectors end up far apart

### Word2Vec vs Bag of Words

**Bag of Words:**
- "car" and "automobile" are completely unrelated (different words in vocabulary)
- A document about cars has no similarity to a document about automobiles
- Treats each word independently

**Word2Vec:**
- "car" and "automobile" vectors are close together (they mean similar things)
- A document about cars is similar to a document about automobiles
- Captures semantic relationships

This is why Word2Vec is powerful: it understands meaning, not just word identity.

---

## Text Classification: From Embeddings to Predictions

Let's build a complete pipeline: turn raw text into a classification (e.g., sentiment: positive/negative).

### Example: Movie Review Sentiment Classification

**Goal:** Given a movie review, predict positive or negative sentiment.

**Data:**
```
"This movie was amazing! Best film I've seen all year." → Positive
"Terrible plot and awful acting. Total waste of time." → Negative
```

### Pipeline Step 1: Embed the Text

Convert each word to a vector using pre-trained Word2Vec (trained on billions of words).

```
Review: "amazing best film"
Vectors:
  amazing: [0.2, -0.1, 0.5, ...]  (100-dim vector)
  best:    [0.1,  0.3, 0.4, ...]
  film:    [0.15, 0.2, 0.45, ...]
```

### Pipeline Step 2: Aggregate Vectors

Since the classifier needs a single vector per review, aggregate the word vectors. Common approaches:
- **Mean pooling:** Average the vectors [0.183, 0.133, 0.45]
- **Max pooling:** Take max element-wise [0.2, 0.3, 0.5]
- **Sum:** Add all vectors [0.55, 0.4, 1.35]

Let's use mean pooling: **Review vector: [0.183, 0.133, 0.45, ...]**

### Pipeline Step 3: Classify

Feed the aggregated vector into a classifier (logistic regression, neural network, SVM):

```
Input: [0.183, 0.133, 0.45, ...]  (100-dim review vector)
Classifier: Trained to map review vectors → sentiment scores
Output: 0.87  (87% confidence: Positive)
```

The classifier learned: vectors that are high in dimensions associated with "amazing", "best" → positive sentiment.

### Why This Works

The classifier doesn't learn individual words. It learns that **certain patterns in the aggregated vector space** correlate with positive reviews. Because Word2Vec has already captured meaning, the classifier can focus on sentiment-relevant patterns.

---

## Comparing the Approaches

| Approach | Representation | Pro | Con |
|----------|---|---|---|
| **TF-IDF + Classifier** | Sparse word-count vector | Fast, interpretable | Loses semantic relationships |
| **Word2Vec + Classifier** | Dense semantic vectors | Captures meaning, generalises better | Requires pre-trained model |
| **Character n-grams** | Sequence of chars | Handles typos | Loses word meaning |

**In practice:**
- **TF-IDF:** Fast baseline for classification. Use when you have minimal compute and want interpretability
- **Word2Vec:** Better performance on sentiment and intent classification. Use when accuracy matters
- **Pre-trained BERT/GPT:** State-of-the-art for most tasks. More powerful but requires GPU (coming in lesson 3.10)

---

## Quick Check Questions — Part 4

**Question 4.1**: In Word2Vec, the vector for "king" minus "man" plus "woman" gives something close to "queen". What does this tell you about how Word2Vec encodes grammatical relationships?

**Sample Answer:**
Word2Vec captures the gender dimension as a direction in vector space. "king" and "queen" differ mainly by a "gender" vector. "man" and "woman" have roughly the same gender difference. So subtracting one and adding the other applies the same gender transformation. This shows embeddings capture composable, interpretable features — not just raw similarity.

**Question 4.2**: A sentiment classifier using Word2Vec achieves 92% accuracy on test reviews. A TF-IDF classifier achieves 88%. Why might Word2Vec win?

**Sample Answer:**
Word2Vec understands that "excellent" and "superb" mean similar things (close vectors), while TF-IDF treats them as independent words. When the test set uses "superb" but training used "excellent", Word2Vec generalises better because it has already learned they're related. TF-IDF sees them as unrelated.

**Question 4.3**: You're classifying customer support tickets by priority (urgent/normal). Would you use Word2Vec embeddings trained on Wikipedia, or embeddings trained on 1 million support tickets?

**Sample Answer:**
The 1 million support tickets. Domain-specific embeddings are better. Wikipedia embeddings would put "server" and "computer" close together (they're semantically related), but for support tickets, "server crash" and "slow network" might both be urgent for different reasons. Support ticket embeddings would learn the language and patterns specific to your domain.

---

## Hackathon Lens 🔨

Throughout this lesson, you've learned the building blocks of NLP. For the "Make It Click" learning app hackathon, consider:

1. **Sentiment Analyser for Product Reviews**: Build an interactive tool where users paste a product review, and your app shows:
   - Raw sentiment (positive/negative probability)
   - Which words contributed most to the sentiment (visualise TF-IDF or embedding weights)
   - A slider showing how tweaking the review text changes sentiment (e.g., removing "but" to flip sentiment)

2. **"Jargon Explainer" Tool**: A document where users paste technical text. The app:
   - Identifies the most distinctive words (TF-IDF)
   - Looks up simple definitions or analogies for each word
   - Rewrites the text in plain English

3. **Document Similarity Engine**: Users upload two documents (research papers, job descriptions, contracts):
   - App computes TF-IDF similarity
   - Shows which passages are most similar
   - Recommends "similar documents in this corpus"

4. **Word Embedding Explorer**: An interactive visualisation:
   - Users type a word ("king")
   - App finds similar words ("queen", "prince")
   - Users can add/subtract words ("king" - "man" + "woman")
   - Shows the result in a 2D projection of semantic space

Which of these excites you? Start collecting ideas and scenarios in your notes — you'll build one with your team in the final hackathon!

---

## Summary

In this lesson, you've learned:

- **Why NLP is hard**: Language is ambiguous, context-dependent, and vast
- **How to preprocess text**: Tokenise, lowercase, remove punctuation, remove stopwords, stem/lemmatise
- **When to use stemming vs lemmatisation**: Stemming for speed, lemmatisation for accuracy
- **Named Entity Recognition**: Identify people, places, organisations in text
- **N-gram language models**: Predict next word based on history
- **Bag of Words & TF-IDF**: Represent documents as vectors, weight words by uniqueness
- **Word embeddings**: Represent words as semantic vectors where similar words are close
- **Text classification pipeline**: Embed → Aggregate → Classify

You're ready for studies.md to get hands-on. Choose a scenario that excites you!
