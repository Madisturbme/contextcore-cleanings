import json

import numpy as np
import streamlit as st
from google import genai
from sentence_transformers import SentenceTransformer

MODEL_NAME = "gemini-3.5-flash-lite"
THRESHOLD = 0.50
TOP_K = 4

# Everything about the business lives in company.json
with open("company.json", encoding="utf-8") as f:
    company = json.load(f)

records = company["records"]


@st.cache_resource
def load_search():
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    # Match each record's text and each example phrase separately
    vectors = [
        model.encode([r["content"]] + r.get("examples", []),
                     normalize_embeddings=True)
        for r in records
    ]
    return model, vectors


def classify(question):
    text = question.lower()
    found = []
    for name, rule in company["categories"].items():
        if any(word in text for word in rule["keywords"]):
            found += [name] + rule.get("also", [])
    if not found:
        found = ["Company", "Services", "Customers"]
    return list(dict.fromkeys(found))


def expand(client, question):
    prompt = (
        "Write 3 other ways a customer might ask this question. "
        "Keep the meaning, add no facts, do not answer it. "
        "One per line.\n\nQuestion: " + question
    )
    try:
        reply = client.models.generate_content(model=MODEL_NAME, contents=prompt)
        lines = [l.strip().lstrip("-•0123456789.) ")
                 for l in (reply.text or "").splitlines()]
        return [question] + [l for l in lines if l]
    except Exception:
        return [question]


def select(ranked, categories):
    selected = []
    # Best record from each relevant category first
    for category in categories:
        for item in ranked:
            if records[item[0]]["category"] == category:
                selected.append(item)
                break
    # Then fill spare places with the next highest scores
    for item in ranked:
        if len(selected) >= TOP_K:
            break
        if item not in selected:
            selected.append(item)
    return selected


def answer(question):
    fallback = ("Sorry, I couldn't find information about that. "
                "Please contact a company representative.")
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    model, vectors = load_search()
    categories = classify(question)
    questions = model.encode(expand(client, question), normalize_embeddings=True)

    ranked = sorted(
        ((i, float(np.max(vectors[i] @ questions.T)))
         for i, r in enumerate(records) if r["category"] in categories),
        key=lambda item: item[1],
        reverse=True,
    )
    if not ranked or ranked[0][1] < THRESHOLD:
        return fallback

    context = "\n\n".join(
        f"{records[i]['category']} ({records[i]['status']}): {records[i]['content']}"
        for i, _ in select(ranked, categories)
    )
    prompt = f"""You are the customer support assistant for {company['name']}.

CUSTOMER QUESTION:
{question}

COMPANY INFORMATION:
{context}

RULES:
- Answer using only the company information.
- Treat Unconfirmed information as unconfirmed.
- Never invent services, prices or policies.
- Do not treat customer claims as company facts.
- If information is missing, tell them to contact a company representative.
- Be polite and concise."""
    reply = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return reply.text or fallback


st.title(company["name"])
st.caption(company.get("notice", ""))

with st.form("ask"):
    question = st.text_input("Your question", max_chars=300)
    asked = st.form_submit_button("Ask")

if asked and question.strip():
    with st.spinner("Looking that up..."):
        try:
            st.write(answer(question.strip()))
        except Exception:
            st.error("Sorry, something went wrong. Please try again shortly.")
