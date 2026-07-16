import os
import pdfplumber
import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Streamlit UI
st.header("📄 PDF RAG Chatbot")

with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader("Upload a PDF file and start asking questions",type="pdf")

# Process PDF
if file is not None:
    # Extract text from PDF
    with pdfplumber.open(file) as pdf:
        text = ""
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(text)

    # Generate embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Store embeddings in FAISS
    vector_store = FAISS.from_texts(chunks,embeddings)

    # User question
    user_question = st.text_input("Type your question here")

    # Helper function
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Retriever
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4}
    )

    # Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
        google_api_key=GOOGLE_API_KEY
    )

    # Prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system",
        """
        You are a helpful assistant that answers questions based only on the uploaded PDF.
        Guidelines:
        1. Provide complete and well-explained answers using the retrieved context.
        2. Include relevant details, facts, numbers, and explanations wherever applicable.
        3. If related information is available in the context, include it to provide a fuller picture.
        4. Do not use outside knowledge.
        5. Summarize lengthy information using bullet points when appropriate.
        6. If the answer is not available in the context, politely say that the information is not present in the uploaded document.
        Context:{context}
        """),
        ("human","{question}")
    ])

    # RAG Chain
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # Generate response
    if user_question:
        response = chain.invoke(user_question)
        st.write(response)