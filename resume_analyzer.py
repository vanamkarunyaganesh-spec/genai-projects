import os
import sys
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from groq import Groq

# -------- STEP 1: Load PDF --------
def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


# -------- STEP 2: Split into chunks --------
def split_text(text, chunk_size=500):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks


# -------- STEP 3: Create embeddings --------
def create_embeddings(chunks):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(chunks)
    return embeddings, model


# -------- STEP 4: Store in FAISS --------
def create_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index


# -------- STEP 5: Retrieve relevant chunks --------
def retrieve(query, model, index, chunks, k=3):
    query_vec = model.encode([query])
    distances, indices = index.search(query_vec, k)
    return [chunks[i] for i in indices[0]]


# -------- STEP 6: Ask LLM --------
def ask_llm(context, question):
    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    prompt = f"""
Answer ONLY using the given context.

Context:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


# -------- MAIN --------
if len(sys.argv) != 2:
    sys.exit("Usage: python resume_analyzer.py path/to/resume.pdf")
if not os.getenv("GROQ_API_KEY"):
    sys.exit("Set the GROQ_API_KEY environment variable first.")
pdf_path = sys.argv[1]

text = load_pdf(pdf_path)
chunks = split_text(text)

embeddings, model = create_embeddings(chunks)
index = create_faiss_index(embeddings)

while True:
    query = input("\nAsk something (type 'exit' to quit): ")
    if query.lower() == "exit":
        break

    relevant_chunks = retrieve(query, model, index, chunks)
    context = "\n".join(relevant_chunks)

    answer = ask_llm(context, query)
    print("\nAnswer:", answer)