# 3.9 NLP: Assignment — Real-World Text Analytics

**Persona:** You are a data scientist at a media company analysing audience feedback across articles, videos, and social media. Your task is to build three interconnected NLP systems to help the editorial team understand and improve audience engagement.

---

## Exercise 1: Text Preprocessing Pipeline & Word Importance Analysis

### Objective

Given a dataset of 1,000 audience comments (from articles, videos, social media), build a complete preprocessing pipeline and identify the most informative words using TF-IDF.

### Requirements

1. **Load and explore** the audience comment dataset (provided or your own). What's the distribution of comment lengths? Any obvious patterns?

2. **Implement a preprocessing pipeline**:
   - Tokenisation
   - Lowercasing
   - Remove punctuation
   - Remove stopwords
   - Lemmatisation (not stemming — preserve word meaning for analysis)
   
   Show the results on 5 sample comments: original vs processed.

3. **Compare word frequencies**: Before and after preprocessing
   - **Before**: Report the top 20 most common tokens. What do you notice? (Likely: punctuation, stopwords dominate)
   - **After**: Report the top 20 most common tokens after preprocessing. What changed?
   
   Create a side-by-side bar chart.

4. **Identify the top 20 most informative words using TF-IDF**:
   - This is different from "most frequent" words
   - TF-IDF weights by how unique each word is to individual comments (see lesson.md for explanation)
   - Use scikit-learn's TfidfVectorizer with max_features=100
   - Extract the global IDF scores for each word: higher IDF = more informative across the corpus
   
   Report the top 20 words by IDF score. These are the words that most distinguish different audience comments.

5. **Interpretation**:
   - What are the most informative words? Do they align with your domain knowledge of what matters for audience feedback?
   - Why might editorial team care about these informative words vs the most frequent words?
   - Suggest: which words should the editorial team monitor most closely? (e.g., "engagement", "frustration", "clarity")

### Deliverables

- Preprocessing pipeline code (cleaned, commented)
- Bar chart: top 20 words before vs after preprocessing
- Table: top 20 most informative words by TF-IDF IDF score
- 1 paragraph: interpretation of findings

---

## Exercise 2: Document Similarity & Article Recommendation Engine

### Objective

Build a content recommendation system: given any article (or comment), return the 3 most similar articles from the corpus to suggest related reading.

### Requirements

1. **Prepare article corpus**:
   - Source 10–20 articles (from your media company, Medium, news sites, or use provided corpus)
   - Store as CSV: id, title, content, category (optional)

2. **Build TF-IDF vectoriser**:
   - Fit on article content
   - Create a TF-IDF matrix for all articles

3. **Implement similarity search**:
   - Given a query article (or query text), compute cosine similarity to all other articles
   - Return top 3 most similar articles
   - Function signature:
   ```python
   def recommend_articles(query_text, vectoriser, tfidf_matrix, articles_df, top_k=3):
       # Returns DataFrame of top_k most similar articles with similarity scores
   ```

4. **Evaluate qualitatively**:
   - For 5 test articles, use your function to get recommendations
   - Manually check: Do the recommendations make sense? Are they actually related?
   - Document your findings in a table:
   
   | Query Article | Rec 1 | Rec 1 Sim | Rec 2 | Rec 2 Sim | Rec 3 | Rec 3 Sim | Quality |
   |---|---|---|---|---|---|---|---|
   | "Why Machine Learning Works" | "Introduction to ML" | 0.87 | "Data Science 101" | 0.65 | "Statistics Basics" | 0.52 | ✓ Good |
   
   - Quality assessment: "Good" (all relevant), "Mixed" (mostly relevant), or "Poor" (not relevant)

5. **Interpretation**:
   - What percentage of recommendations were relevant?
   - When did the system recommend irrelevant articles? Why?
   - How would you improve the system? (e.g., filter by category, adjust vectoriser, use embeddings instead)

### Deliverables

- TF-IDF search function (clean, well-commented)
- Qualitative evaluation table (5+ test cases)
- 2 paragraphs: strengths of the system, limitations, and ideas for improvement

---

## Exercise 3: Sentiment Analysis & Audience Satisfaction Insights

### Objective

Build a sentiment classifier to categorise audience feedback as positive, negative, or neutral. Use the classifier to identify which topics drive satisfaction and which drive dissatisfaction.

### Requirements

1. **Label training data**:
   - Take 200–300 audience comments
   - Manually label each as: Positive (audience satisfied/engaged), Negative (audience frustrated/critical), or Neutral (no clear sentiment)
   - Store as CSV: comment, sentiment_label
   - Note: Labelling is time-consuming but critical. Do 50–100 manually; if you have more, use a sampling strategy

2. **Choose vectorisation method**:
   - Option A: **TF-IDF** — classical, fast, interpretable
   - Option B: **Word2Vec embeddings** — better semantic understanding, requires pre-trained model
   - Option C: **Character n-grams** — handles typos and slang
   
   Justify your choice in 1 paragraph.

3. **Train a classifier**:
   - Split: 70% train, 30% test
   - Algorithm choice (any is fine):
     - Logistic Regression (fast, interpretable)
     - SVM (good for text)
     - Random Forest (ensemble, often robust)
     - Neural network (if using embeddings)
   - Report training time and prediction time

4. **Evaluate thoroughly**:
   - **Overall accuracy**: Percentage of correct predictions
   - **Per-class metrics** (report for each sentiment class):
     - Precision: Of predicted X, how many are actually X?
     - Recall: Of actual X, how many did we find?
     - F1-score: Harmonic mean
   
   Example output:
   ```
                precision    recall  f1-score   support
        Positive       0.91      0.89      0.90       45
        Negative       0.87      0.92      0.89       38
        Neutral        0.80      0.75      0.77       27
        
        accuracy                            0.88       110
   ```

5. **Interpret confusion matrix**:
   - Show the confusion matrix as a table or heatmap
   - Plain English interpretation: Where does the model struggle?
   
   Example: "The model confuses Neutral with Positive 15% of the time, likely because both lack strong negative language. It performs best on Negative feedback, probably because critical comments use distinctive language."

6. **Actionable insights**:
   - For each sentiment category, extract the **most distinctive words** (highest TF-IDF weights for each class, or attention weights if using neural network)
   
   Example:
   ```
   Positive sentiment drivers: "engaging", "clear", "helpful", "insightful"
   Negative sentiment drivers: "confusing", "boring", "poorly-written", "inaccurate"
   Neutral indicators: "okay", "fine", "decent"
   ```

7. **Recommendation to editorial team**:
   - Write a 1-paragraph recommendation: Which sentiment categories should the team focus on?
   - Data-driven reasoning: If negative comments are 30% of total, focus on reducing them. If positive comments are growing 5% month-over-month, identify what's working.
   - Specific action: "Based on the most distinctive words in negative feedback ('confusing' appears in 45% of negative comments), we recommend: a) simplifying article introductions, b) adding visual explanations for complex concepts."

### Deliverables

- Labelled dataset (200–300 comments with sentiment labels)
- Vectorisation method choice and justification
- Trained classifier (code, clean and commented)
- Evaluation metrics:
  - Overall accuracy
  - Per-class precision, recall, F1
  - Confusion matrix with plain English interpretation
- Sentiment-specific insights:
  - Most distinctive words per sentiment class
  - 1-paragraph editorial recommendation based on data

---

## Assessment Rubric

| Criterion | Excellent (4) | Good (3) | Developing (2) | Incomplete (1) |
|-----------|---|---|---|---|
| **Exercise 1: Preprocessing** | Pipeline is complete, well-commented; comparison is clear; TF-IDF insights are thoughtful | Pipeline works; comparison shown; some insights provided | Pipeline partial or unclear; comparison missing; minimal insights | Pipeline missing or broken |
| **Exercise 1: Interpretation** | Explains why informative words matter; suggests editorial actions | Explains difference between frequency and informativeness | Describes process but minimal analysis | No interpretation |
| **Exercise 2: Similarity Engine** | Function is robust, handles edge cases; evaluation is thorough with 5+ test cases | Function works; evaluation done on 3–4 cases; mostly sensible results | Function works but simple; evaluation incomplete or mostly negative results | Function broken or missing |
| **Exercise 2: Evaluation Quality** | All 5+ test cases are well-documented; limitations clearly identified; improvements are specific and thoughtful | Most test cases documented; some limitations noted; improvements are reasonable | Few test cases documented; limited analysis; vague improvements | Minimal or no evaluation |
| **Exercise 3: Data Labelling** | 200–300 labels with high consistency; labelling strategy is thoughtful | 150–250 labels, mostly consistent | <150 labels or obvious inconsistencies | Labels missing or unusable |
| **Exercise 3: Vectorisation** | Choice is justified with clear reasoning; appropriate for sentiment task | Choice is justified with some reasoning; reasonable for task | Choice made but poorly justified | No clear choice or justification |
| **Exercise 3: Classifier Training** | Model is well-trained; evaluation is thorough (accuracy + per-class metrics + confusion matrix) | Model trains and evaluates; metrics reported | Model trains but evaluation incomplete | Model fails or won't train |
| **Exercise 3: Interpretation** | Confusion matrix interpreted in detail; distinctive words clearly extracted; editorial recommendation is specific and actionable | Confusion matrix interpreted; words identified; recommendation is reasonable | Confusion matrix described but not deeply interpreted; recommendation vague | Minimal interpretation |
| **Code Quality** | Well-commented, functions are reusable, good variable names, no redundancy | Mostly commented, generally clear, some redundancy | Minimal comments, some unclear sections | Code is unreadable or broken |
| **Final Report** | All three exercises documented clearly; insights are cohesive; recommendations are backed by data | Exercises documented; insights mostly clear; recommendations present | Basic documentation; minimal insights; weak recommendations | Missing documentation or incoherent |

---

## Submission Checklist

- [ ] Exercise 1 code, bar chart (before/after frequencies), TF-IDF words table
- [ ] Exercise 1 interpretation paragraph
- [ ] Exercise 2 similarity function
- [ ] Exercise 2 evaluation table (5+ test cases)
- [ ] Exercise 2 improvement plan
- [ ] Exercise 3 labelled dataset (CSV)
- [ ] Exercise 3 vectorisation justification
- [ ] Exercise 3 classifier code
- [ ] Exercise 3 evaluation metrics (accuracy, per-class precision/recall/F1, confusion matrix)
- [ ] Exercise 3 distinctive words per sentiment class
- [ ] Exercise 3 editorial recommendation paragraph
- [ ] Final summary: Bind exercises 1–3 together in a cohesive report. What did you learn? What would you do differently next time?

---

## Tips for Success

1. **Start small**: Use a subset of data for testing, scale up once the pipeline works
2. **Document as you go**: Don't leave interpretation to the end
3. **Iterate**: If sentiment classifier performs poorly, consider: more training data, different vectorisation, different algorithm
4. **Be honest about limitations**: A 75% accuracy classifier with clear limitations is better than claiming 95%
5. **Focus on actionability**: Every finding should connect to something the editorial team can do
6. **Use visuals**: Bar charts, confusion matrix heatmap, word clouds — make insights visible

---

## Learning Outcomes

By completing this assignment, you will:

- Master the complete NLP preprocessing pipeline
- Understand TF-IDF and when to use classical vs semantic approaches
- Build a working document similarity system (useful for recommendation, duplicate detection, etc.)
- Train, evaluate, and interpret a multi-class sentiment classifier
- Translate model outputs into actionable insights for a real business context
- Practice the full machine learning workflow: data → preprocessing → modelling → evaluation → recommendations

Good luck! 🚀
