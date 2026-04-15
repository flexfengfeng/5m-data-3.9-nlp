# 3.9 NLP: Local Jupyter Setup

This lesson uses a local Jupyter notebook with the `ml` conda environment. This section will guide you through setup and verification.

## Prerequisites

- Conda installed on your machine ([conda installation guide](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html))
- The `ml` environment already created (from earlier modules)

## Step 1: Activate the Conda Environment

Open your terminal and activate the `ml` environment:

```bash
conda activate ml
```

You should see `(ml)` appear at the start of your terminal prompt.

## Step 2: Install Required NLP Libraries

Run the following command to install the necessary packages:

```bash
pip install nltk spacy scikit-learn
```

This installs:
- **nltk**: Python's Natural Language Toolkit for text processing and preprocessing
- **spacy**: Industrial-strength NLP library with pre-trained models
- **scikit-learn**: Machine learning library (we'll use it for TF-IDF vectorisation and cosine similarity)

## Step 3: Download NLTK Data Files

After installing NLTK, download the required language data. Start a Python interpreter:

```bash
python
```

Then run these commands:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
exit()
```

**What these download:**
- `punkt`: A sentence and word tokeniser
- `stopwords`: Lists of common words (the, a, is, etc.) that you'll often remove during preprocessing

## Step 4: Download spaCy English Model

Download spaCy's pre-trained English model:

```bash
python -m spacy download en_core_web_sm
```

This model enables:
- Tokenisation (splitting text into words)
- Part-of-speech tagging
- Named Entity Recognition (identifying people, places, organisations)
- Dependency parsing

The `sm` (small) version is lightweight and suitable for learning.

## Step 5: Smoke Test — Verify Everything Works

Create a test Python script called `test_setup.py`:

```python
# Test imports
import nltk
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("✓ nltk imported successfully")
print("✓ spacy imported successfully")
print("✓ scikit-learn imported successfully")

# Quick NLTK test
from nltk.tokenize import word_tokenize
sentence = "Natural language processing is fascinating!"
tokens = word_tokenize(sentence)
print(f"✓ NLTK tokenisation works: {tokens}")

# Quick spaCy test
nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple is looking at buying U.K. startup for $1 billion")
print(f"✓ spaCy loaded successfully")
print(f"  Named entities: {[(ent.text, ent.label_) for ent in doc.ents]}")

# Quick scikit-learn test
vectoriser = TfidfVectorizer()
corpus = ["machine learning", "deep learning", "learning algorithms"]
X = vectoriser.fit_transform(corpus)
print(f"✓ TF-IDF vectoriser works: created {X.shape[1]} features")

similarity = cosine_similarity(X[0:1], X[1:2])
print(f"✓ Cosine similarity works: similarity between first two documents = {similarity[0][0]:.3f}")

print("\n✅ All smoke tests passed! You're ready to begin lesson 3.9.")
```

Run the test:

```bash
python test_setup.py
```

You should see all checkmarks (✓) and a final success message.

## Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'nltk'`

**Solution:** Ensure you're in the `ml` conda environment and you've run `pip install nltk`. Verify with:

```bash
conda list nltk
```

### Issue: `OSError: [E050] Can't find model 'en_core_web_sm'`

**Solution:** The spaCy model didn't download correctly. Re-run:

```bash
python -m spacy download en_core_web_sm
```

### Issue: NLTK download commands hang or fail

**Solution:** This sometimes happens on slower networks. Try downloading via the NLTK downloader GUI:

```python
import nltk
nltk.download()
```

This opens a graphical window where you can manually select and download `punkt` and `stopwords`.

### Issue: Permission errors when installing packages

**Solution:** Ensure you're in the `ml` environment before installing:

```bash
conda activate ml
pip install --user nltk spacy scikit-learn
```

### Issue: Jupyter notebook kernel shows as Python (not ml)

**Solution:** While the notebook is open, click **Kernel** → **Change kernel** and select the `ml` environment. Alternatively, install the ipykernel in your ml environment:

```bash
conda activate ml
pip install ipykernel
python -m ipykernel install --user --name ml
```

## Running Jupyter for This Lesson

Once setup is complete, navigate to your notebooks folder and start Jupyter:

```bash
conda activate ml
jupyter notebook
```

A browser window will open. Create a new notebook and select the `ml` kernel. You're now ready to begin lesson 3.9.

## What's Next

Once setup is verified, proceed to **lesson.md** for the NLP theory and concepts, then **studies.md** for hands-on practice exercises.
