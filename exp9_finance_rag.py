# Experiment No. 9: Developing Healthcare or Finance Application using Generative AI

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# 1. Verified Financial Knowledge Base
knowledge_base = [
    "Equity Mutual Funds held for more than 12 months qualify for Long-Term Capital Gains (LTCG) tax at 12.5% above Rs. 1.25 lakh.",
    "Section 80C allows tax deductions up to Rs. 1.5 lakh per financial year on ELSS funds, PPF, and EPF contributions.",
    "Systematic Investment Plans (SIPs) mitigate market volatility through rupee-cost averaging across market cycles."
]

# 2. Vectorize Knowledge Base
vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(knowledge_base)

def finance_rag_assistant(user_query):
    query_vec = vectorizer.transform([user_query])
    scores = cosine_similarity(query_vec, doc_vectors).flatten()
    best_idx = int(np.argmax(scores))
    context = knowledge_base[best_idx]

    # Grounded Prompt Template for Generative LLM
    response = (
        f"[Retrieved Context (Score: {scores[best_idx]:.2f})]: {context}\n"
        f"[Grounded AI Response]: Based on current tax rules, {context}"
    )
    return response

query = "What is the tax deduction limit under Section 80C for ELSS?"
print("User Query:", query)
print("-" * 65)
print(finance_rag_assistant(query))
