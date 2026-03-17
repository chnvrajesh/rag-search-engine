from pydantic import BaseModel
class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from utils.MyRagClient import MyRagClient
from utils.DocumentProcessor import DocumentProcessor
import os


app = FastAPI()

# Move WebLinkRequest and endpoint below app creation
class WebLinkRequest(BaseModel):
    url: str

@app.post("/add_weblink")
def add_weblink(request: WebLinkRequest):
    url = request.url.strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        return JSONResponse(status_code=400, content={"status": "error", "message": "Invalid URL. Must start with http:// or https://"})
    try:
        processor = DocumentProcessor()
        chunks = processor.readAndChunkDocument(url)
        processor.embedAndStoreDocuments(chunks)
        return JSONResponse(content={"status": "success", "message": f"Web link added and embedded: {url}"})
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": f"Error: {e}"})

# Allow CORS for all origins (customize as needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"] ,
    allow_headers=["*"]
)

rag_client = MyRagClient()

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/upload")
def upload_document(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as f:
        f.write(file.file.read())
    rag_client.ingest(file_path)
    return {"message": f"File '{file.filename}' uploaded and ingested."}

@app.post("/search")
def search(request: SearchRequest):
    results = rag_client.query(request.query, request.top_k)
    # Ensure results is always a list
    if results is None:
        results = []
    elif not isinstance(results, list):
        results = [results]
    print(f"Search query: {request.query}, Top K: {request.top_k}, Results: {len(results)}")
    return JSONResponse(content={
        "query": request.query,
        "results": results
    })

@app.get("/documents")
def list_documents():
    documents = rag_client.db_manager.list_documents()
    return JSONResponse(content={"documents": documents})
