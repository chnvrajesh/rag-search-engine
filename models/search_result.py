from pydantic import BaseModel

class SearchResult(BaseModel):
    document_id: str
    score: float
    content: str
