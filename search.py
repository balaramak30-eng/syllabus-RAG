import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv
import os

# STEP 1: Load API key

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env")

client_ai = genai.Client(api_key=api_key)

# STEP 2: Load embedding model

model = SentenceTransformer("all-MiniLM-L6-v2")

# STEP 3: Connect to ChromaDB

client_db = chromadb.PersistentClient(
    path="chroma_store"
)

collection = client_db.get_collection(
    name="syllabus_collection"
)

# STEP 4: Ask user question

question = input("Ask your syllabus question: ")

# STEP 5: Convert question into embedding

question_embedding = model.encode([question])

# STEP 6: Retrieve relevant chunks

results = collection.query(
    query_embeddings=question_embedding.tolist(),
    n_results=3
)

retrieved_chunks = results["documents"][0]

context = "\n\n".join(retrieved_chunks)

# STEP 7: Prepare prompt for Gemini

prompt = f"""
You are a university syllabus teaching assistant.

Answer the student's question using ONLY the
provided syllabus context.

Explain concepts clearly with examples.

If the answer is not available in the context,
tell the student that the syllabus does not
contain enough information.

SYLLABUS CONTEXT:
{context}

STUDENT QUESTION:
{question}

ANSWER:
"""

# STEP 8: Generate answer

response = client_ai.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

# STEP 9: Display final answer

print("\n===== AI ANSWER =====\n")
print(response.text)
