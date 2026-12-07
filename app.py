import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv
import os

# STEP 1: Page configuration

st.set_page_config(
    page_title="AI Syllabus Assistant",
    page_icon="📚",
    layout="centered"
)

st.title("📚 AI Syllabus Assistant")
st.caption("Ask questions from your Computation Structures syllabus")

# STEP 2: Load API key

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API key not found in .env")
    st.stop()

# STEP 3: Load resources

@st.cache_resource
def load_resources():

    model = SentenceTransformer("all-MiniLM-L6-v2")

    db_client = chromadb.PersistentClient(
        path="chroma_store"
    )

    collection = db_client.get_collection(
        name="syllabus_collection"
    )

    ai_client = genai.Client(api_key=api_key)

    return model, collection, ai_client


try:
    model, collection, ai_client = load_resources()

except Exception as e:
    st.error(f"Error loading resources: {e}")
    st.stop()

# STEP 4: Initialize chat history

if "messages" not in st.session_state:
    st.session_state.messages = []

# STEP 5: Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# STEP 6: Chat input

question = st.chat_input(
    "Ask something about your syllabus..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching your syllabus..."):

            try:

                # Convert question into embedding

                question_embedding = model.encode([question])

                # Retrieve relevant chunks

                total_records = collection.count()

                if total_records == 0:
                    st.warning("Your syllabus database is empty.")
                    st.stop()

                results = collection.query(
                    query_embeddings=question_embedding.tolist(),
                    n_results=min(3, total_records)
                )

                chunks = results["documents"][0]

                context = "\n\n".join(chunks)

                # Prepare prompt

                prompt = f"""
                You are a university syllabus teaching assistant.

                Answer using only the provided syllabus context.

                Explain concepts clearly with examples.
                If information is missing, say so.

                SYLLABUS CONTEXT:
                {context}

                STUDENT QUESTION:
                {question}

                ANSWER:
                """

                # Generate Gemini response

                response = ai_client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt
                )

                answer = response.text or "No answer was generated."

                st.markdown(answer)

                # Display retrieved sources

                with st.expander("View retrieved syllabus content"):
                    for i, chunk in enumerate(chunks):
                        st.write(f"**Chunk {i+1}**")
                        st.write(chunk)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"Something went wrong: {e}")

# STEP 7: Sidebar

with st.sidebar:

    st.header("Project Information")

    st.write("📚 CS Syllabus RAG")

    st.write("Vector Database: ChromaDB")

    st.write("Embedding Model: MiniLM-L6-v2")

    st.write("LLM: Gemini")

    st.write("Stored chunks:", collection.count())

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
