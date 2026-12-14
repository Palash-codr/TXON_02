"""
TXON Task 02 - Text Keyword Search & Document Q&A
Build a simplified Document Question-Answering script that searches through
a collection of text files, finds relevant paragraphs via keyword scoring,
and uses an LLM (Google AI Studio / Gemini) to answer user questions based
on that context.

Run: python main.py
"""

import os
import re
import string
from collections import Counter
from typing import List, Tuple

from google import genai

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

API_KEY = os.environ.get("GEMINI_API_KEY", "YOUR_API_KEY_HERE")
MODEL_NAME = "gemini-3.8-flash"          # Free tier model on Google AI Studio
DOCS_DIR = os.path.join(os.path.dirname(__file__), "docs")
TOP_K = 3                                # Number of relevant paragraphs to retrieve

client = genai.Client(api_key=API_KEY)


# ─────────────────────────────────────────────
# 1. LOAD DOCUMENTS & SPLIT INTO PARAGRAPHS
# ─────────────────────────────────────────────

def load_documents(docs_dir: str) -> List[str]:
    """Load all .txt files from the docs directory and return raw text."""
    docs: List[str] = []
    for filename in sorted(os.listdir(docs_dir)):
        if filename.endswith(".txt"):
            filepath = os.path.join(docs_dir, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                docs.append(f.read())
    return docs


def split_into_paragraphs(texts: List[str]) -> List[str]:
    """Split loaded texts into paragraphs (separated by blank lines or newlines)."""
    paragraphs: List[str] = []
    for text in texts:
        # Split on double newlines (blank-line separation), fallback to single newlines
        chunks = re.split(r"\n\s*\n", text)
        for chunk in chunks:
            chunk = chunk.strip()
            if chunk:
                paragraphs.append(chunk)
    # Also split very long paragraphs at sentence boundaries (> 800 chars)
    final: List[str] = []
    for p in paragraphs:
        if len(p) > 800:
            sentences = re.split(r"(?<=[.!?])\s+", p)
            buffer = ""
            for s in sentences:
                if len(buffer) + len(s) + 1 > 800:
                    if buffer:
                        final.append(buffer.strip())
                    buffer = s
                else:
                    buffer += (" " if buffer else "") + s
            if buffer.strip():
                final.append(buffer.strip())
        else:
            final.append(p)
    return final


# ─────────────────────────────────────────────
# 2. KEYWORD SCORING (BASIC TF-IDF-LIKE)
# ─────────────────────────────────────────────

def tokenize(text: str) -> List[str]:
    """Lowercase and extract alphanumeric tokens, removing common stopwords."""
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
        "to", "for", "of", "and", "or", "but", "it", "its", "this",
        "that", "with", "as", "by", "from", "be", "has", "have", "had",
        "do", "does", "did", "will", "would", "can", "could", "i", "you",
        "he", "she", "we", "they", "them", "his", "her", "their", "our",
    }
    raw = re.findall(r"[a-zA-Z][a-zA-Z_\-]*", text.lower())
    return [w for w in raw if w not in stop_words and len(w) > 2]


def score_relevance(query: str, paragraphs: List[str]) -> List[Tuple[str, float]]:
    """
    Score each paragraph by how many query keywords appear in it.
    Returns list of (paragraph, score) sorted by score descending.
    """
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    query_counts = Counter(query_tokens)
    results: List[Tuple[str, float]] = []

    for para in paragraphs:
        para_tokens = tokenize(para)
        para_counts = Counter(para_tokens)
        # Count overlap: how many query terms appear in this paragraph
        overlap = 0
        for word, q_count in query_counts.items():
            overlap += min(para_counts.get(word, 0), q_count)
        if overlap > 0:
            # Normalise by paragraph length so longer paragraphs don't always win
            score = overlap / len(para_tokens)
            results.append((para, score))

    results.sort(key=lambda x: x[1], reverse=True)
    return results


def retrieve_context(query: str, paragraphs: List[str], k: int = TOP_K) -> str:
    """Return the top-k most relevant paragraphs as a single context string."""
    scored = score_relevance(query, paragraphs)
    top = scored[:k]
    if not top:
        return ""
    context_parts = []
    for i, (para, _) in enumerate(top, 1):
        context_parts.append(f"[Context {i}]\n{para}")
    return "\n\n".join(context_parts)


# ─────────────────────────────────────────────
# 3. LLM PROMPT & ANSWER GENERATION
# ─────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a helpful document Q&A assistant. You must answer the user's question "
    "STRICTLY based on the provided context. If the answer is not in the context, "
    "say 'I could not find that information in the provided documents.' "
    "Do not make up or infer information that is not present."
)

USER_TEMPLATE = """CONTEXT:
{context}

QUESTION: {question}

Answer based only on the context above. Keep it concise (2-4 sentences)."""


def generate_answer(question: str, context: str) -> str:
    """Send the question + context to the LLM and return the answer."""
    user_prompt = USER_TEMPLATE.format(context=context, question=question)

    if not context:
        return "No relevant paragraphs found. I cannot answer this question from the available documents."

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=user_prompt,
        config={"system_instruction": SYSTEM_PROMPT},
    )
    return response.text


# ─────────────────────────────────────────────
# 4. INTERACTIVE LOOP
# ─────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  TXON Task 02 - Document Q&A Assistant")
    print("=" * 55)

    # Load documents
    print(f"\nLoading documents from '{DOCS_DIR}' ...")
    texts = load_documents(DOCS_DIR)
    if not texts:
        print("No .txt files found in the docs folder. Please add some first.")
        return

    paragraphs = split_into_paragraphs(texts)
    print(f"Loaded {len(paragraphs)} paragraphs across {len(texts)} document(s).\n")

    print("Type your question below (or 'quit' to exit):")
    print("-" * 55)

    while True:
        question = input("\nQ: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            print("\nGoodbye!")
            break
        if not question:
            continue

        # Retrieve relevant context
        context = retrieve_context(question, paragraphs)

        # Generate answer
        print("\nGenerating answer...")
        answer = generate_answer(question, context)

        print(f"\nA: {answer}")
        print("-" * 55)


if __name__ == "__main__":
    main()
