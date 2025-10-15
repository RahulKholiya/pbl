# frontend/app.py

import streamlit as st
import requests
import os
import sys

# Add the project root directory to the Python path for module imports
# This is the FIX for the ModuleNotFoundError
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend import core

# --- Helper Functions ---

def setup_vector_store():
    """
    Processes all valid documents in the study_materials folder, but only
    if the vector store (faiss_index) does not already exist.
    This saves API calls and processing time.
    """
    # API Quota Saver: Check if the index already exists.
    if os.path.exists("faiss_index"):
        st.success("Vector store already exists. Ready to chat!")
        return

    st.info("Processing documents for the first time... This may take a moment.")
    folder_path = './study_materials'
    
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    
    doc_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith(('.pdf', '.txt'))]
    
    if not doc_paths:
        st.error("No PDF or TXT files found in the 'study_materials' folder.")
        return

    raw_text = core.get_docs_text(doc_paths)
    
    if not raw_text:
        st.warning("No text could be extracted from the documents. Please check the files.")
        return

    text_chunks = core.get_text_chunks(raw_text)
    core.get_vector_store(text_chunks)
    st.success("Documents processed and Vector Store is ready!")

# --- Main Application UI ---

st.set_page_config(page_title="AI Study Coach", layout="wide")

st.title("AI-Powered Personalized Study Coach 🎓")
st.write("I can answer questions about your documents or from my general knowledge.")

# Initialize session state variables
if "messages" not in st.session_state:
    st.session_state.messages = []
if "use_rag" not in st.session_state:
    st.session_state.use_rag = True  # Default to Study Coach mode

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Setup & Controls")
    if st.button("Process Study Materials"):
        setup_vector_store()
    
    st.header("Mode")
    st.session_state.use_rag = st.toggle(
        "Answer from my documents only (Study Coach Mode)",
        value=st.session_state.use_rag,
        help="ON: Answers are based only on your uploaded documents.\nOFF: Uses general AI knowledge."
    )
    if st.session_state.use_rag:
        st.info("You are in **Study Coach Mode**.")
    else:
        st.info("You are in **General AI Mode**.")

# --- Chat Interface ---

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept user input
if prompt := st.chat_input("Ask me anything..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display assistant response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("Thinking... 🤔")
        
        try:
            # Send the request to the FastAPI backend
            api_url = "http://127.0.0.1:8000/ask"
            payload = {"question": prompt, "use_rag": st.session_state.use_rag}
            
            response = requests.post(api_url, json=payload)
            response.raise_for_status() # Raise an exception for bad status codes (4xx or 5xx)
            
            ai_answer = response.json()["answer"]
            message_placeholder.markdown(ai_answer)
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": ai_answer})
            
        except requests.exceptions.RequestException as e:
            error_message = f"Could not connect to the backend. Please ensure it's running. Error: {e}"
            message_placeholder.error(error_message)
            st.session_state.messages.append({"role": "assistant", "content": error_message})
