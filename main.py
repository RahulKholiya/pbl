from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .models import QueryRequest, QueryResponse
from . import core

app = FastAPI(
    title="AI Study Coach API",
    description="API for the AI-Powered Personalized Study Coach",
    version="1.0.0"
)

# Allow requests from the Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins for simplicity in development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", tags=["Root"])
def read_root():
    """Root endpoint to check if the server is running."""
    return {"Project": "AI-Powered Personalized Study Coach is running!"}

@app.post("/ask", response_model=QueryResponse, tags=["AI"])
async def ask_question(request: QueryRequest):
    """
    Receives a question and a mode (RAG vs. General),
    gets an answer from the AI core, and returns it.
    """
    answer = core.handle_user_query(request.question, request.use_rag)
    return QueryResponse(answer=answer)
