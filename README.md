# TXON Task 02 - Text Keyword Search & Document Q&A

A simplified document question-answering script that searches through a collection of text files, finds the most relevant paragraphs using keyword scoring, and uses an LLM to answer user questions strictly based on that context.

## How it works

1. **Load** - All `.txt` files in the `docs/` folder are loaded and split into paragraphs.
2. **Retrieve** - The user's question is tokenized, and each paragraph is scored by how many of the question's keywords appear in it (simple TF-IDF-style keyword matching).
3. **Answer** - The top 3 most relevant paragraphs are passed to the Google Gemini API along with the question, and a grounded answer is generated.

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey)
3. Set your API key as an environment variable:
   ```
   # Windows (PowerShell)
   $env:GEMINI_API_KEY="your_key_here"

   # Linux / macOS
   export GEMINI_API_KEY="your_key_here"
   ```
4. Add your own `.txt` files to the `docs/` folder (or use the sample docs provided).

## Run

```
python main.py
```

You will be prompted to type questions. Type `quit` to exit.

## Example

```
Q: What is overfitting in machine learning?

A: Overfitting happens when a model learns the training data too well,
   including its noise and random fluctuations, and performs poorly on
   new, unseen data. Regularization techniques like L1 and L2 penalties
   help prevent this.
```

## Tech stack

Python, Google AI Studio (Gemini 2.0 Flash API), basic keyword scoring
