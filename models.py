from pydantic import BaseModel

class QueryRequest(BaseModel):
    """Defines the structure for a user's question to the API."""
    question: str
    use_rag: bool = True  # Flag to switch between RAG and General AI modes

class QueryResponse(BaseModel):
    """Defines the structure for the AI's answer from the API."""
    answer: str
