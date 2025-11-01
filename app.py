import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# --- Load environment variables ---
load_dotenv()

# --- Streamlit Page Config ---
st.set_page_config(page_title="Bukhari | Document Q/A Assistant", page_icon="💠", layout="wide")

# --- Custom CSS (Font Sizes Reduced) ---
st.markdown("""
<style>
    /* Main Streamlit App and Background */
    .stApp {
        background-color: #FFFFFF;
        font-family: "Google Sans", "Segoe UI", sans-serif;
    }

    /* Page Title/Header: REMOVE TOP PADDING */
    .st-emotion-cache-18ni9cb { /* Custom styling for the title/header area */
        display: flex;
        justify-content: center;
        align-items: center;
        padding-top: 0.5rem; 
    }
    
    /* Center the main content when no chat is happening */
    .initial-state-container {
        display: flex;
        flex-direction: column;
        align-items: center;
        /* Shift content up */
        padding-top: 10vh; 
        text-align: center;
    }
    
    /* Title and Subheader for Initial State */
    .title-text {
        font-size: 1.2rem; 
        font-weight: 700;
        color: #1a1a1a;
        margin-bottom: 0.1rem;
    }
    .subtitle-text {
        font-size: 1.0rem; 
        color: #707070;
        margin-bottom: 2.5rem;
    }
    
    /* Style for the File Uploader in the initial state */
    .stFileUploader {
        border: 2px dashed #E5E7EB;
        border-radius: 12px;
        padding: 40px;
        width: 100%;
        max-width: 700px;
        transition: border 0.3s ease;
    }
    
    /* Styling for Chat Messages to look cleaner */
    .stChatMessage {
        border-radius: 18px;
        padding: 10px 15px;
        margin: 10px 0;
        max-width: 90%;
    }
    /* User messages */
    .stChatMessage .stMarkdown:first-child p {
        background-color: #E5E7EB; /* Light grey background */
        color: #1a1a1a;
        border-radius: 18px 18px 0 18px;
        padding: 10px 15px;
    }
    /* Assistant messages */
    .stChatMessage:not(:has(.stMarkdown:first-child p)) .stMarkdown {
        background-color: #F0F4FF; /* Light blue background for Assistant */
        color: #1a1a1a;
        border-radius: 18px 18px 18px 0;
        padding: 10px 15px;
        border: 1px solid #c2d4f8;
    }
    
</style>
""", unsafe_allow_html=True)

# --- Session State Initialization ---
if "pdf_uploaded" not in st.session_state:
    st.session_state.pdf_uploaded = False
if "messages" not in st.session_state:
    st.session_state.messages = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

# --- Sidebar Configuration ---
st.sidebar.title("⚙️ Reset")
# Use st.secrets or environment variables first
groq_api_key = os.getenv("GROQ_API_KEY") or st.sidebar.text_input("Groq API Key", type="password")
openrouter_api_key = os.getenv("OPENROUTER_API_KEY") or st.sidebar.text_input("OpenRouter API Key", type="password")

if st.sidebar.button("🔄 Reset Chat & Documents"):
    for key in list(st.session_state.keys()):
        if key not in ["groq_api_key", "openrouter_api_key"]: # Preserve API keys in sidebar
            del st.session_state[key]
    st.session_state.pdf_uploaded = False
    st.session_state.messages = []
    st.session_state.qa_chain = None
    st.rerun()

# --- QA Setup Function ---
@st.cache_resource(show_spinner="⚙️ Processing documents...")
def setup_qa_chain(pdf_files, groq_key, openrouter_key):
    """Sets up the RAG chain for Q&A."""
    all_docs = []
    with tempfile.TemporaryDirectory() as tmpdir:
        # Save uploaded files to a temporary directory
        for pdf_file in pdf_files:
            tmp_path = os.path.join(tmpdir, pdf_file.name)
            with open(tmp_path, "wb") as f:
                f.write(pdf_file.read())
            
            # Load documents
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            all_docs.extend(docs)

    # Split documents
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = splitter.split_documents(all_docs)

    # Embeddings setup
    embeddings = OpenAIEmbeddings(
        openai_api_key=openrouter_key,
        openai_api_base="https://openrouter.ai/api/v1"
    )

    # Vector store and Retriever
    vectorstore = FAISS.from_documents(split_docs, embeddings)
    retriever = vectorstore.as_retriever()

    # LLM and Prompt setup
    llm = ChatGroq(
        groq_api_key=groq_key,
        model_name="llama-3.3-70b-versatile"
    )

    prompt = ChatPromptTemplate.from_template("""
    You are a helpful AI document assistant. Your goal is to answer questions
    concisely and clearly based *only* on the provided context from the documents.
    If the answer isn’t found in the context, you MUST respond with:
    "I couldn't find that in your document."

    Context: {context}
    Question: {question}
    Answer:
    """)

    # RAG Chain
    qa_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return qa_chain

# --- Chat Function ---
def handle_chat_input():
    """
    Processes the user's question and updates the chat history.
    The input text is retrieved from st.session_state using the key of st.chat_input.
    """
    prompt_text = st.session_state.chat_input 
    
    if not prompt_text:
        return

    # 1. Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt_text})

    # 2. Get AI response
    with st.spinner("🤖 Thinking..."):
        try:
            qa_chain = st.session_state.qa_chain
            # Use the retrieved prompt_text
            answer = qa_chain.invoke(prompt_text) 
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as e:
            st.session_state.messages.append({"role": "assistant", "content": f"An error occurred: {e}"})
            st.error("There was an issue processing your request.")

# --- UI Logic ---

# Main Title/Header
st.title("💠 Bukhari Document Q/A Assistant")
# Removed st.markdown("---") to reduce vertical space

# --- Initial Upload State ---
if not st.session_state.pdf_uploaded:
    
    st.markdown('<div class="initial-state-container">', unsafe_allow_html=True)
    st.markdown('<div class="title-text">Start Chatting with Your PDFs</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle-text">Upload your documents below and ask questions.</div>', unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader(
        "Upload PDF Documents", 
        type="pdf", 
        accept_multiple_files=True, 
        label_visibility="collapsed"
    )
    
    if uploaded_files:
        if groq_api_key and openrouter_api_key:
            # Process files and set up QA chain
            st.session_state.qa_chain = setup_qa_chain(uploaded_files, groq_api_key, openrouter_api_key)
            st.session_state.pdf_uploaded = True
            st.session_state.messages.append(
                {"role": "assistant", 
                 "content": f"✅ Documents processed successfully! I'm ready to answer questions about your {len(uploaded_files)} PDF(s)."}
            )
            st.rerun() # Rerun to switch to the chat interface
        else:
            st.warning("Please provide both Groq and OpenRouter API keys in the sidebar to proceed.")

    st.markdown("</div>", unsafe_allow_html=True)

# --- Chat Interface State ---
else:
    # 1. Display Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 2. Handle New Input
    st.chat_input("Ask a question about your documents...", on_submit=handle_chat_input, key="chat_input")