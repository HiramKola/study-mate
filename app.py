# Study Mate: An AI-Powered PDF-Based Chatbot (Fast & Redesigned)
# This version is optimized for faster model loading and features a modern, ChatGPT-like interface.

# --- 1. Import Necessary Libraries ---
import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 2. Caching Models for Performance ---
# Using smaller, faster models to improve response time.
@st.cache_resource
def load_models():
    """Loads all the required AI models with caching."""
    logging.info("Loading AI models...")
    # OPTIMIZED: Using a smaller, faster model for embeddings.
    embedding_model = SentenceTransformer('paraphrase-MiniLM-L3-v2')
    
    # NOTE: The QA pipeline is no longer the primary answering mechanism, but can be kept for other uses or removed.
    # We will now use the summarizer for answering.
    qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
    
    # OPTIMIZED: Using a smaller summarization model.
    summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-6-6")
    
    logging.info("AI models loaded successfully.")
    return embedding_model, qa_pipeline, summarizer

# --- 3. Core PDF and Q&A Functions ---
# (These functions remain largely the same, but are robust)

def extract_text_from_pdf(uploaded_files):
    """Extracts and chunks text from uploaded PDF files."""
    full_text = ""
    for uploaded_file in uploaded_files:
        try:
            doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
            for page in doc:
                full_text += page.get_text("text", sort=True) + "\n"
            doc.close()
        except Exception as e:
            logging.error(f"Error processing file {uploaded_file.name}: {e}")
            st.error(f"Could not process {uploaded_file.name}. It might be corrupted or not a valid PDF.")
            return None, None
            
    chunks = [chunk.strip() for chunk in full_text.split('\n\n') if len(chunk.strip()) > 100] # Chunk by paragraphs, ignore small ones
    if not chunks: # If paragraph split fails, split by a fixed number of words
        words = full_text.split()
        chunks = [' '.join(words[i:i+200]) for i in range(0, len(words), 200)]

    logging.info(f"Extracted and split text into {len(chunks)} chunks.")
    return chunks, full_text

def summarize_text(full_text, summarizer):
    """Generates a summary for the text content."""
    if not full_text:
        return "No text was extracted to generate a summary."
    
    logging.info("Generating summary...")
    try:
        # Summarize the beginning of the text for a quick overview
        summary = summarizer(full_text, max_length=200, min_length=50, do_sample=False)[0]['summary_text']
        return summary
    except Exception as e:
        logging.error(f"Error during summarization: {e}")
        return "Sorry, I couldn't create a summary for this document."

def create_faiss_index(text_chunks, embedding_model):
    """Creates a FAISS index for fast semantic search."""
    if not text_chunks:
        return None
    logging.info("Generating embeddings and creating FAISS index...")
    embeddings = embedding_model.encode(text_chunks, convert_to_tensor=False)
    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)
    logging.info(f"FAISS index created with {index.ntotal} vectors.")
    return index

def search_and_answer(query, index, text_chunks, embedding_model, summarizer_pipeline):
    """
    Searches for relevant chunks and generates a short, key-point summary as an answer.
    """
    if index is None:
        return "The document has not been processed yet.", ""

    logging.info(f"Searching for relevant context for query: '{query}'")
    query_embedding = embedding_model.encode([query])
    distances, indices = index.search(query_embedding, 5) # Retrieve top 5 relevant chunks
    relevant_chunks = [text_chunks[i] for i in indices[0]]
    context = "\n\n".join(relevant_chunks)

    logging.info("Generating key-point answer from context...")
    # NEW: Use the summarizer on the context to get a concise answer
    try:
        # Set length for a short, 3-5 line answer
        answer = summarizer_pipeline(context, max_length=100, min_length=25, do_sample=False)[0]['summary_text']
    except Exception as e:
        logging.error(f"Error during answer summarization: {e}")
        answer = "I found relevant information but had trouble summarizing it. Please see the context."

    return answer, context

# --- 4. Streamlit User Interface ---

# Page Configuration
st.set_page_config(page_title="StudyMate 2.0", page_icon="📚", layout="centered")

# Custom CSS for a cleaner, more modern look (DARK THEME)
st.markdown("""
    <style>
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .st-chat-message-container {
        padding: 0.5rem;
    }
    .stChatMessage {
        background-color: #262730;
        border-radius: 0.5rem;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.2);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .st-emotion-cache-1c7y2kd {
        flex-direction: row;
        align-items: center;
    }
    .st-emotion-cache-4oy321 {
        padding-left: 10px;
    }
    .stButton>button {
        width: 100%;
        border-radius: 0.5rem;
    }
    .stTextInput>div>div>input {
        background-color: #262730;
        color: #FAFAFA;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #FAFAFA;
    }
    .st-expander header {
        color: #FAFAFA !important;
    }
    </style>
""", unsafe_allow_html=True)

# --- UI Flow ---

# Title and header
st.title("📚 StudyMate 2.0")
st.markdown("Your personal AI assistant for studying smarter with your PDFs.")

# Load models once
embedding_model, qa_pipeline, summarizer = load_models()

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed" not in st.session_state:
    st.session_state.processed = False

# Step 1: File Uploader
if not st.session_state.processed:
    st.subheader("Upload Your PDFs to Get Started")
    uploaded_files = st.file_uploader(
        "Drag and drop your files here",
        type="pdf",
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if st.button("Process Documents", type="primary") and uploaded_files:
        with st.spinner("Analyzing your documents... This may take a moment."):
            st.session_state.text_chunks, full_text = extract_text_from_pdf(uploaded_files)
            
            if st.session_state.text_chunks:
                st.session_state.faiss_index = create_faiss_index(st.session_state.text_chunks, embedding_model)
                summary = summarize_text(full_text, summarizer)
                
                # Clear chat history and start a new session
                st.session_state.messages = []
                welcome_message = f"*Hello! I've analyzed your document(s). Here's a quick summary:*\n\n> {summary}\n\nNow, what would you like to know?"
                st.session_state.messages.append({"role": "assistant", "content": welcome_message})
                st.session_state.processed = True
                st.rerun() # Rerun the script to move to the chat view
            else:
                st.error("Failed to extract text. Please check your files and try again.")

# Step 2: Chat Interface
else:
    # Display previous messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle new user input
    if prompt := st.chat_input("Ask me anything about your documents..."):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, context = search_and_answer(
                    prompt, 
                    st.session_state.faiss_index, 
                    st.session_state.text_chunks, 
                    embedding_model, 
                    summarizer # Use summarizer for answering
                )
                
                response_content = f"{answer}\n\n"
                st.markdown(response_content)
                
                with st.expander("Click to see the source from your document"):
                    st.write(context)

        # Add assistant response to history
        st.session_state.messages.append({"role": "assistant", "content": response_content})

    if st.button("Start Over with New Documents"):
        # Reset the entire session state
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()