import streamlit as st
import os
import sqlite3
from datetime import datetime #to store timestamps
from dotenv import load_dotenv
from groq import Groq
from PyPDF2 import PdfReader #to extract text from pdf
from qdrant_client import QdrantClient #vector database
from qdrant_client.models import VectorParams, Distance, PointStruct
#vectorParams - decides how vectors are stored, distance - similarity metric (used to search)
from sentence_transformers import SentenceTransformer #to get embeddings


load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="Chatbot", layout="wide")
st.title("chatbot")

VECTOR_DIM = 384 #Size of embeddings produced by all-MiniLM-L6-v2
COLLECTION_NAME = "documents"

qdrant = QdrantClient(location=":memory:") #it uses Ram, data disappears after session

qdrant.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=VECTOR_DIM,
        distance=Distance.COSINE
    )
)

embedder = SentenceTransformer("all-MiniLM-L6-v2")



conn = sqlite3.connect("chat.db", check_same_thread=False)
cur = conn.cursor()
#creates tables to store
cur.execute("""
CREATE TABLE IF NOT EXISTS chat (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user TEXT,
    bot TEXT,
    timestamp TEXT
)
""")
conn.commit()


groq_client = Groq(api_key=GROQ_API_KEY)


def ask_groq(prompt: str) -> str:
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                #Sets AI behavior
                "role": "system",
                "content": "You are a helpful, clear, and honest assistant."
            },
            {
                #actual question
                "role": "user",
                "content": prompt
            }
        ]
    )
    return response.choices[0].message.content #reply from llm


uploaded = st.file_uploader("Upload a PDF (optional)", type=["pdf"])

#checks for pdf is uploaded or not, if yes collects all text, chunks it, find embeddings.. store in qdrant
if uploaded:
    reader = PdfReader(uploaded)
    full_text = ""

    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            full_text += extracted + "\n"

    chunks = [full_text[i:i + 500] for i in range(0, len(full_text), 500)]

    points = []
    for idx, chunk in enumerate(chunks):
        vec = embedder.encode(chunk).tolist()
        points.append(
            PointStruct(
                id=idx,
                vector=vec,
                payload={"text": chunk}
            )
        )

    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    st.success("document processed and stored")



#to maintain sessions
if "messages" not in st.session_state:
    st.session_state.messages = []

question = st.text_input("Ask anything (general or document-based)")

if st.button("Send") and question:
    st.session_state.messages.append(("user", question))

    # Embed question
    query_vec = embedder.encode(question).tolist()

    # Retrieve context
    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        limit=3
    )

    context = "\n".join(
        [hit.payload["text"] for hit in results.points]
    )




    if context.strip():
        final_prompt = f"""
Use the context below to answer the question.
If the answer is not present in the context, say you do not know.

Context:
{context}

Question:
{question}
"""
    else:
        final_prompt = f"""
Answer the following question normally.

Question:
{question}
"""

    answer = ask_groq(final_prompt)

    st.session_state.messages.append(("bot", answer))

    cur.execute(
        "INSERT INTO chat (user, bot, timestamp) VALUES (?, ?, ?)",
        (question, answer, datetime.now().isoformat())
    )
    conn.commit()


#to print chat
for role, msg in st.session_state.messages:
    if role == "user":
        st.markdown(f"**You:** {msg}")
    else:
        st.markdown(f"**Bot:** {msg}")
