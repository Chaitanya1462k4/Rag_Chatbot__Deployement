import os
import streamlit as st
import chromadb

from groq import Groq
from dotenv import load_dotenv


# ---------------------------------------
# PAGE CONFIG
# ---------------------------------------

st.set_page_config(
    page_title="NovaTech Assistant",
    page_icon="🤖",
    layout="centered",
)


# ---------------------------------------
# LOAD ENVIRONMENT VARIABLES
# ---------------------------------------

load_dotenv()

groqaiapikey = os.getenv("GROQ_API_KEY")

if not groqaiapikey:
    st.error("GROQ_API_KEY not found. Please add it to your .env file.")
    st.stop()


# ---------------------------------------
# DATA FOLDER
# ---------------------------------------

DATA_FOLDER = os.path.join(os.path.dirname(__file__), "data")


# ---------------------------------------
# UI HEADER
# ---------------------------------------

st.title("🤖 NovaTech Knowledge Assistant")

st.caption(
    "Ask questions about HR policies, engineering standards, "
    "onboarding, products, and security policies."
)

st.divider()


# ---------------------------------------
# LOAD RAG PIPELINE
# ---------------------------------------


@st.cache_resource
def load_rag():
    # Create Groq client
    client = Groq(api_key=groqaiapikey)

    # Read documents
    documents = {
        "hr_policy": "company_hr_policy.txt",
        "engineering_standards": "engineering_standards.txt",
        "onboarding_guide": "onboarding_guide.txt",
        "product_knowledge_base": "product_knowledge_base.txt",
        "security_policy": "security_policy.txt",
    }

    all_chunks = []

    # CHUNKING FUNCTION
    def chunk_document(document: str, source: str):
        paragraphs = document.strip().split("\n\n")
        chunks = []

        for para in paragraphs:
            para = para.strip()
            if len(para) < 50:
                continue
            if para.startswith("==="):
                continue
            chunks.append({"content": para, "source": source})

        return chunks

    # LOAD AND CHUNK DOCUMENTS
    for source, filename in documents.items():
        file_path = os.path.join(DATA_FOLDER, filename)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                document = f.read()
        except FileNotFoundError:
            # skip missing files but log
            continue

        chunks = chunk_document(document, source)
        all_chunks.extend(chunks)

    # CHROMADB
    chromadb_client = chromadb.EphemeralClient()
    collection = chromadb_client.create_collection(name="company_docs")

    document_list = []
    ids = []
    metadatas = []

    for i, chunk in enumerate(all_chunks):
        document_list.append(chunk["content"])
        ids.append(f"id_{i}")
        metadatas.append({"source": chunk["source"]})

    if document_list:
        collection.add(documents=document_list, ids=ids, metadatas=metadatas)

    return collection, client, len(all_chunks)


# ---------------------------------------
# INITIALIZE RAG
# ---------------------------------------

with st.spinner("Loading and indexing company documents..."):
    collection, client, total_chunks = load_rag()

st.success(f"Ready! {total_chunks} document chunks indexed.")


# ---------------------------------------
# RETRIEVAL FUNCTION
# ---------------------------------------


def retrieve(question: str, n_results: int = 3):
    results = collection.query(query_texts=[question], n_results=n_results)
    return results.get("documents", [])[0], results.get("metadatas", [])[0]


# ---------------------------------------
# RAG FUNCTION
# ---------------------------------------


def ask_rag(question: str, n_results: int = 3):
    chunks, sources = retrieve(question, n_results)

    # Combine retrieved chunks
    context = "\n\n".join(chunks)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful NovaTech company assistant. "
                "Answer questions using ONLY the provided context. "
                "If the context does not contain enough information, "
                "say 'I don't have enough information to answer this.' "
                "Be concise and direct."
            ),
        },
        {
            "role": "user",
            "content": (f"Context:\n{context}\n\n" f"---\n\n" f"Question: {question}"),
        },
    ]

    # CALL GROQ MODEL
    response = client.chat.completions.create(model="openai/gpt-oss-120b", messages=messages)
    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "sources": list(set(source["source"] for source in sources)),
        "chunks": list(zip(chunks, sources)),
    }


# ---------------------------------------
# CHAT HISTORY
# ---------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Show sources for assistant responses
        if message["role"] == "assistant" and message.get("sources"):
            st.caption(f"📚 Sources: {', '.join(message['sources'])}")
            with st.expander("View retrieved document chunks"):
                for i, (chunk, source) in enumerate(message["chunks"], 1):
                    st.markdown(f"**Chunk {i} — `{source['source']}`**")
                    st.info(chunk)


# ---------------------------------------
# CHAT INPUT
# ---------------------------------------
question = st.chat_input(
    "Ask a question about company policies..."
)

if question and question.strip():

    # Display user message
    with st.chat_message("user"):
        st.markdown(question)

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):
            result = ask_rag(question)

        # Display answer
        st.markdown(result["answer"])

        # Display sources
        st.caption(
            f"📚 Sources: {', '.join(result['sources'])}"
        )

        # Show retrieved chunks
        with st.expander("View retrieved document chunks"):

            for i, (chunk, source) in enumerate(
                result["chunks"],
                1
            ):
                st.markdown(
                    f"**Chunk {i} — `{source['source']}`**"
                )

                st.info(chunk)

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "chunks": result["chunks"]
    })


