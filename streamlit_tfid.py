import os
import streamlit as st
from groq import Groq
from dotenv import load_dotenv

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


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

            chunks.append({
                "content": para,
                "source": source
            })

        return chunks


    # LOAD AND CHUNK DOCUMENTS
    for source, filename in documents.items():

        file_path = os.path.join(DATA_FOLDER, filename)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                document = f.read()

        except FileNotFoundError:
            continue

        chunks = chunk_document(document, source)

        all_chunks.extend(chunks)


    # PREPARE DOCUMENTS FOR TF-IDF
    document_list = []
    sources = []

    for chunk in all_chunks:

        document_list.append(chunk["content"])

        sources.append(chunk["source"])


    # CREATE TF-IDF VECTORS
    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    tfidf_matrix = vectorizer.fit_transform(
        document_list
    )


    return (
        document_list,
        sources,
        vectorizer,
        tfidf_matrix,
        client,
        len(all_chunks)
    )


# ---------------------------------------
# INITIALIZE RAG
# ---------------------------------------

with st.spinner("Loading and indexing company documents..."):

    (
        document_list,
        sources,
        vectorizer,
        tfidf_matrix,
        client,
        total_chunks
    ) = load_rag()


st.success(
    f"Ready! {total_chunks} document chunks indexed."
)


# ---------------------------------------
# RETRIEVAL FUNCTION
# ---------------------------------------

def retrieve(question: str, n_results: int = 3):

    # Convert question into TF-IDF vector
    question_vector = vectorizer.transform(
        [question]
    )

    # Calculate cosine similarity
    similarity_scores = cosine_similarity(
        question_vector,
        tfidf_matrix
    ).flatten()

    # Get top matching indices
    top_indices = np.argsort(
        similarity_scores
    )[::-1][:n_results]

    retrieved_chunks = []
    retrieved_sources = []

    for index in top_indices:

        retrieved_chunks.append(
            document_list[index]
        )

        retrieved_sources.append({
            "source": sources[index]
        })

    return retrieved_chunks, retrieved_sources


# ---------------------------------------
# RAG FUNCTION
# ---------------------------------------

def ask_rag(question: str, n_results: int = 3):

    chunks, retrieved_sources = retrieve(
        question,
        n_results
    )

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
            "content": (
                f"Context:\n{context}\n\n"
                f"---\n\n"
                f"Question: {question}"
            ),
        },
    ]

    # CALL GROQ MODEL
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages
    )

    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "sources": list(
            set(
                source["source"]
                for source in retrieved_sources
            )
        ),
        "chunks": list(
            zip(chunks, retrieved_sources)
        ),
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

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            st.caption(
                f"📚 Sources: {', '.join(message['sources'])}"
            )

            with st.expander(
                "View retrieved document chunks"
            ):

                for i, (chunk, source) in enumerate(
                    message["chunks"],
                    1
                ):

                    st.markdown(
                        f"**Chunk {i} — {source['source']}**"
                    )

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

        with st.spinner(
            "Searching documents and generating answer..."
        ):
            result = ask_rag(question)

        # Display answer
        st.markdown(result["answer"])

        # Display sources
        st.caption(
            f"📚 Sources: {', '.join(result['sources'])}"
        )

        # Show retrieved chunks
        with st.expander(
            "View retrieved document chunks"
        ):

            for i, (chunk, source) in enumerate(
                result["chunks"],
                1
            ):

                st.markdown(
                    f"**Chunk {i} — {source['source']}**"
                )

                st.info(chunk)

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "chunks": result["chunks"]
    })