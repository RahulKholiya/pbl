import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from pypdf.errors import PdfStreamError
from langchain_core.output_parsers import StrOutputParser

# Load API key from the .env file
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# --- Document Processing ---
# (This section remains unchanged)
def get_docs_text(doc_paths):
    """Extracts text from a list of PDF and TXT documents."""
    text = ""
    for doc_path in doc_paths:
        try:
            if doc_path.endswith(".pdf"):
                loader = PyPDFLoader(doc_path)
            elif doc_path.endswith(".txt"):
                loader = TextLoader(doc_path, encoding='utf-8')
            else:
                print(f"Skipping unsupported file: {doc_path}")
                continue
            
            pages = loader.load_and_split()
            for page in pages:
                text += page.page_content
        except PdfStreamError:
            print(f"Warning: Corrupted or invalid PDF file skipped: {doc_path}")
        except Exception as e:
            print(f"An error occurred while processing {doc_path}: {e}")
    return text

def get_text_chunks(text):
    """Splits a large text into smaller, manageable chunks."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    return text_splitter.split_text(text)

def get_vector_store(text_chunks):
    """Creates and saves a FAISS vector store from text chunks."""
    if not text_chunks:
        print("No text chunks to process. Vector store not created.")
        return
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")
    print("FAISS index created and saved successfully.")

# --- Conversational Chains ---

def get_rag_conversational_chain():
    """Creates the RAG chain for answering questions from document context."""
    prompt_template = """
    You are an AI Study Coach. Your task is to answer the user's question based only on the provided context.
    Provide a detailed and comprehensive answer. If the information is not in the context, clearly state:
    "The answer is not available in the provided documents." Do not invent answers.\n\n
    Context:\n {context}?\n
    Question: \n{question}\n

    Answer:
    """
    # THE FIX: Revert to the stable "gemini-pro" model name
    model = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    return load_qa_chain(model, chain_type="stuff", prompt=prompt)

def get_general_conversational_chain():
    """Creates a general Q&A chain using modern LangChain syntax."""
    prompt_template = """
    You are a helpful AI assistant. Answer the following question concisely.\n\n
    Question: \n{question}\n

    Answer:
    """
    # THE FIX: Revert to the stable "gemini-pro" model name
    model = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.7)
    prompt = PromptTemplate(template=prompt_template, input_variables=["question"])
    return prompt | model | StrOutputParser()

# --- Main Query Handler ---

def handle_user_query(user_question, use_rag):
    """Routes the user's query to the appropriate AI logic (RAG or General)."""
    if use_rag:
        try:
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
            docs = db.similarity_search(user_question)
            
            if not docs:
                return "I couldn't find relevant information in your documents for this question."

            chain = get_rag_conversational_chain()
            response = chain.invoke({"input_documents": docs, "question": user_question})
            return response.get("output_text", "Sorry, I could not generate a response.")
        except FileNotFoundError:
            return "Vector store not found. Please click 'Process Study Materials' first."
        except Exception as e:
            print(f"!!! ERROR IN RAG MODE: {e}") 
            return f"An error occurred in Study Coach mode: {e}"
    else:
        try:
            chain = get_general_conversational_chain()
            return chain.invoke({"question": user_question})
        except Exception as e:
            print(f"!!! ERROR IN GENERAL AI MODE: {e}")
            return f"An error occurred in General AI mode: {e}"

