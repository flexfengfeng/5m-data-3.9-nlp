# 3.9 NLP: Studies & Practice — Hands-On Exercises (60 min total)

Complete all three tasks. Each task includes a scenario, mini-exercises with sample answers, and reflection questions.

---

## TASK 1: NLP FUNDAMENTALS & PREPROCESSING (20 min)

### Scenario

You're a data analyst at a customer service company with 50,000 customer support tickets. Your task: automatically categorise tickets by topic (billing, technical, account, etc.) before building any classification model. But first, you need to clean and prepare the text. Raw support tickets are messy: customers use caps lock, misspelling, special characters, slang. A preprocessing pipeline will standardise this raw text.

---

### Mini-Exercise 1A: Trace a Preprocessing Pipeline

**Raw sentence (from a real support ticket):**
```
"The PRODUCT is AMAZING!!! Arrived in 2 days. 10/10 would recommend :)"
```

**Your task:** List every preprocessing step you would apply and show what the text looks like after each step.

**Sample Answer:**

1. **Tokenisation** (split into words):
   ```
   ['The', 'PRODUCT', 'is', 'AMAZING', '!', '!', '!', 'Arrived', 'in', '2', 'days', '.', '10', '/', '10', 'would', 'recommend', ':)']
   ```
   18 tokens.

2. **Lowercasing:**
   ```
   ['the', 'product', 'is', 'amazing', '!', '!', '!', 'arrived', 'in', '2', 'days', '.', '10', '/', '10', 'would', 'recommend', ':)']
   ```
   Now all words are lowercase.

3. **Remove punctuation and special characters:**
   ```
   ['the', 'product', 'is', 'amazing', 'arrived', 'in', '2', 'days', '10', '10', 'would', 'recommend']
   ```
   Down to 12 tokens.

4. **Remove stopwords** (the, is, in):
   ```
   ['product', 'amazing', 'arrived', 'days', '10', '10', 'would', 'recommend']
   ```
   Now 8 tokens. Removed high-frequency words with low meaning.

5. **Stemming** (reduce to root forms):
   ```
   ['product', 'amaz', 'arriv', 'day', '10', '10', 'would', 'recommend']
   ```
   Note: "amazing" → "amaz", "arrived" → "arriv", "days" → "day". These are rough stems, not real words, but they capture the root.

**Final output:** 8 informative tokens, standardised and ready for machine learning.

---

### Mini-Exercise 1B: Ambiguity in Language

**Your task:** "Bank" can mean a financial institution or the side of a river. List two other English words with multiple very different meanings. Why does this ambiguity make NLP harder than tabular data machine learning?

**Sample Answer:**

Two other ambiguous words:
1. **"Lead"**: a metal (the roof is made of lead), or to guide (she leads the team)
2. **"Bow"**: the front of a ship (the bow hits the iceberg), or to bend (bow down respectfully)

**Why this makes NLP harder:**

Tabular ML works with numbers: a "feature" column has a single meaning (age, salary, count). An NLP system must infer the meaning of a word from context. "I sat on the bank and watched the river flow" vs "I withdrew cash from the bank." Both use the word "bank", but they mean opposite things. A model trained on one meaning might fail on the other. Tabular ML doesn't have this problem — a feature doesn't change meaning mid-dataset.

---

### Mini-Exercise 1C: Reflection — When to Keep Stopwords

**Your task:** Sentiment analysis models often remove stopwords. But why might removing stopwords hurt a sentiment model? Give one example.

**Sample Answer:**

Removing stopwords hurts because stopwords can reverse meaning. Example: "not good" becomes just "good" after removing "not". The sentiment completely flips! A movie review saying "This film is not good" would be classified as positive if you naively remove the stopword "not", even though it's negative.

**Better approach:** For sentiment analysis, keep stopwords like "not", "never", "very" because they modify meaning. You can remove common stopwords like "the", "a", "is" safely, but be careful with negations.

---

## TASK 2: TF-IDF AND VECTOR SPACE MODELS (20 min)

### Scenario

You're building an internal document search engine for a law firm. Partners have 10,000+ legal documents. When an attorney types a query like "contract enforcement mechanisms", you want to automatically return the 5 most relevant documents. You'll use TF-IDF and cosine similarity to rank documents by relevance.

---

### Mini-Exercise 2A: TF-IDF Scores Across a Corpus

**Your task:** You have three documents in a corpus about different topics:
- **Doc 1**: "machine learning is great" 
- **Doc 2**: "deep learning is fun"
- **Doc 3**: "machine learning algorithms work"

Two words: "the" appears in all three; "backpropagation" appears only in Doc 2.

What would TF-IDF scores for these two words look like? Why?

**Sample Answer:**

**For the word "the" (appears in all 3 docs):**
```
IDF("the") = log(3 / 3) = log(1) = 0
```
IDF = 0 because "the" appears in every document. It's not distinctive.
```
TF-IDF("the") = TF × 0 = 0
```
No matter the TF (how often "the" appears), TF-IDF is always 0. This word won't rank high in search results.

**For "backpropagation" (appears in 1 doc):**
```
IDF("backpropagation") = log(3 / 1) = log(3) ≈ 1.1  (high!)
```
IDF is high because "backpropagation" is rare. It's very distinctive.
```
TF-IDF("backpropagation") ≈ TF × 1.1
```
This word gets a high score. If a search query includes "backpropagation", Doc 2 will rank high.

**Why?** Common words (like "the") appear everywhere and don't distinguish documents. Rare words (like "backpropagation") are distinctive and signal relevance. TF-IDF automatically weights this distinction.

---

### Mini-Exercise 2B: Cosine Similarity Interpretation

**Your task:** In a document search system, cosine similarity between two document vectors is 0.95 in one case and 0.12 in another. In plain English, what does each score mean?

**Sample Answer:**

**Similarity = 0.95:**
The two documents are nearly identical in content. They have almost all the same words with similar frequencies. If someone searches for "X" and two results both have similarity 0.95 to the query, either result would be equally relevant. In practical terms: these documents have nearly the same topic/meaning.

**Similarity = 0.12:**
The two documents are very different. They share few words or the shared words are not distinctive. If Document A has similarity 0.95 to the query and Document B has similarity 0.12, Document A will rank much higher in search results. In practical terms: these documents are about different topics.

**For a search engine:** You'd rank documents by descending similarity. A query about "machine learning" would match documents with high similarity (0.8–1.0) much better than documents with low similarity (0.1–0.3).

---

### Mini-Exercise 2C: Reflection — Limitations of TF-IDF

**Your task:** What is the main limitation of TF-IDF that word embeddings solve? Give an example.

**Sample Answer:**

**Main limitation:** TF-IDF treats each word independently and doesn't capture semantic relationships. 

**Example:** 
- A search for "car" using TF-IDF will NOT match documents about "automobile"
- In TF-IDF, "car" and "automobile" are completely different words
- They have different TF-IDF vectors with no relationship
- A document might be about cars but use the word "automobile", so TF-IDF misses it

**How embeddings solve this:**
- In Word2Vec (embeddings), "car" and "automobile" have vectors that are very close (similar meaning)
- Cosine similarity between them is high (e.g., 0.85)
- An embedding-based search system would find both "car" and "automobile" documents as relevant to a "car" query
- This is much better for real-world use where people use synonyms

---

## TASK 3: WORD EMBEDDINGS (20 min)

### Scenario

You're a data scientist at a job matching platform. Your goal: match job listings to candidate CVs based on semantic meaning, not just keyword matching. A CV that says "developed software" should match a job that says "built applications", even though they use different words. Word embeddings can do this.

---

### Mini-Exercise 3A: Predicting Analogy Relationships

**Your task:** In the Word2Vec vector space, we know:
```
king - man + woman ≈ queen
```

Using this pattern, predict what these analogies might produce:
1. Paris - France + Germany ≈ ?
2. doctor - man + woman ≈ ?

**Sample Answer:**

1. **Paris - France + Germany ≈ Berlin**
   - Just as "queen" is to "king" as "woman" is to "man"
   - "Berlin" is to "Paris" as "Germany" is to "France"
   - Both are capital cities of their respective countries

2. **doctor - man + woman ≈ doctor (or something very close)**
   - This is interesting. In a well-trained embedding, "doctor" might have less gender encoding than "king/queen"
   - The analogy might produce "doctor" itself, or possibly "physician" or another medical term
   - Or it might not produce anything sensible, showing embeddings have limits
   - Real embeddings trained on internet text might show bias: "doctor" might be closer to "he" than "she", so the result could be skewed

---

### Mini-Exercise 3B: Why Embeddings Beat Keyword Matching

**Your task:** A keyword search for "software engineer" jobs returns 0 results when a candidate's CV says "developer". An embedding-based search returns 15 relevant results. What does this demonstrate?

**Sample Answer:**

This demonstrates that **embeddings capture semantic similarity, while keyword search requires exact matches**.

**Keyword search:**
- Looks for exact word matches
- "software engineer" ≠ "developer"
- No overlap → 0 results
- This is a false negative; the job and CV are actually related

**Embedding-based search:**
- "software engineer" and "developer" have similar vectors (both refer to software professionals)
- Cosine similarity is high (0.8+)
- Returns 15 relevant results where the job description or CV uses similar-meaning words: "engineer", "coder", "programmer", "software developer"
- This is a true positive; the system found actual matches despite keyword differences

**Real-world impact:** Candidates with "developer" on their CV wouldn't miss "software engineer" opportunities, and vice versa. Better matching = better outcomes for job seekers and employers.

---

### Mini-Exercise 3C: Reflection — Bias in Word Embeddings

**Your task:** Word embeddings trained on internet text sometimes encode biases. For example, "doctor" might be closer to "he" than "she", or "nurse" closer to "she" than "he". 

Why does this happen? What are the implications?

**Sample Answer:**

**Why bias emerges:**

Embeddings learn from training data. If the training data (e.g., the internet, books, news articles) has gender bias — if doctors are more often referred to with male pronouns in the text — the embedding will capture this pattern. The embedding "sees" that "doctor" and "he" often appear together, so their vectors become closer.

**Implications:**

1. **Perpetuating stereotypes**: An AI hiring system using these embeddings might recommend "nurse" positions to female candidates and "engineer" to males, purely because the embeddings encode historical bias
2. **Incorrect analogies**: The analogy "doctor - man + woman" might produce "nurse" or something else, encoding the false assumption that gender determines profession
3. **Hard to detect**: Bias is baked into the vector space, not obviously visible in the data
4. **Feedback loops**: Biased embeddings in deployed systems lead to biased hiring, which produces more biased data, which trains more biased embeddings

**Mitigation strategies:**
- Audit embeddings for bias (check distances between job words and gender words)
- Use debiased embeddings (researchers have proposed bias removal techniques)
- Combine embeddings with fairness checks in your downstream system
- Be aware that no embedding is perfectly unbiased — recognise and account for limitations

---

## Learning App Idea 🔨 

**What could you build for the hackathon?**

You've now seen embeddings, TF-IDF, sentiment analysis, and document search. Some ideas:

1. **A "similar job finder"**: Upload a job description, and the app finds similar jobs in a corpus using TF-IDF or embeddings
2. **An embedding explorer**: Users type a profession ("engineer"), see related words ("architect", "developer", "coder"), and visualise the vector space
3. **A bias detector**: Paste text and the app highlights potential gender/race stereotypes by checking word embeddings
4. **A résumé keyword matcher**: Upload a résumé and a job description; the app shows which skills match and which are missing
5. **A search quality comparison**: Search for something using both keyword search (naive) and embedding-based search; show the difference in results

Which idea excites you? Write it down for the hackathon!

---

## Bring These to Your Next Session

- Your observations from mini-exercises 1A, 2A, 3A (you'll reference them in discussion)
- Three examples of synonyms in your domain (job matching, customer support, etc.) that keyword search would miss
- One instance of bias you found in a real embedding or dataset (share with the group)

Next: Complete **practice.md** for guided exercises with code, or jump to **assignment.md** if you want a challenge.
