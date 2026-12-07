# STEP 1: Import libraries

import fitz
import chromadb
from sentence_transformers import SentenceTransformer

# STEP 2: Read PDF

pdf_path = "cs_syllabus.pdf"

document = fitz.open(pdf_path)

text = ""

for page in document:
    text += page.get_text()

document.close()

print("PDF extracted successfully")

# STEP 3: Chunking

chunk_size = 500
overlap = 100

chunks = []

start = 0

while start < len(text):

    end = start + chunk_size

    chunk = text[start:end]

    if chunk.strip():
        chunks.append(chunk)

    start += chunk_size - overlap

print("Total chunks:", len(chunks))

# STEP 4: Load embedding model

model = SentenceTransformer("all-MiniLM-L6-v2")

# STEP 5: Generate embeddings

embeddings = model.encode(chunks)

# STEP 6: Display results

print("Embedding shape:", embeddings.shape)

print("First chunk embedding:")

print(embeddings[0])

# STEP 7: Connect to ChromaDB

client = chromadb.PersistentClient(
    path="chroma_store"
)

# STEP 8: Create collection

collection = client.get_or_create_collection(
    name="syllabus_collection"
)

# STEP 9: Store chunks and embeddings

ids = [f"chunk_{i}" for i in range(len(chunks))]

collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=embeddings.tolist()
)

print("Data stored successfully!")

# STEP 10: Check database

print("Total records:", collection.count())
