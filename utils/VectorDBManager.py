import os
from chromadb import chromadb
from langchain_core import documents
from langchain_core.documents import Document
from typing import List, Tuple, Dict, Any
import uuid
import numpy as np

from utils.EmbeddingManager import EmbeddingManager

class DBManager:
    def __init__(self, collection_name: str = "RAGCollection", persist_directory: str = ".db"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        os.makedirs(self.persist_directory, exist_ok=True)
        self.dbClient = chromadb.PersistentClient(path=self.persist_directory)
        self.dbCollection = self.dbClient.get_or_create_collection(collection_name, metadata={"description": "RAG Search Engine Collection", "hnsw:space": "cosine", "num_dimensions": 384 })
        self.embeddingManager = EmbeddingManager()

    def add_document(self, document: Document):
        self.dbCollection.add(documents=[document.content], ids=[document.id], embeddings=[document.embedding])

    def add_documents(self, chunks: list[Document], embeddings: list[np.ndarray]):
        self.dbCollection.add(
            documents=[doc.page_content for doc in chunks],
            ids=[str(uuid.uuid4()) for _ in chunks],
            embeddings=[embedding for embedding in embeddings],
            metadatas=[doc.metadata if isinstance(doc.metadata, dict) else {} for doc in chunks]
        )

    def get_document(self, document_id: str) -> dict:
        return self.dbCollection.get(document_ids=[document_id])

    def delete_document(self, document_id: str):
        self.dbCollection.delete(document_ids=[document_id])

    def update_document(self, document_id: str, updated_document: Document):
        self.dbCollection.update(document_ids=[document_id], documents=[updated_document.content], embeddings=[updated_document.embedding] )

    def search_documents(self, query: str) -> list:
        return self.dbCollection.search(query=query)
    
    def query_documents(self, query_text: str, top_k: int = 5) -> List[Document]:
        query_embedding = self.embeddingManager.encode([query_text])[0]
        # Ensure it’s a 1D list
        if hasattr(query_embedding, "tolist"):
            query_embedding = query_embedding.tolist()

        # Wrap in a list for batch query
        query_embeddings = [query_embedding]
        results = self.dbCollection.query(query_embeddings=query_embeddings, n_results=top_k)
        docs = []
        # results['documents'], results['metadatas'] are lists of lists (batch size 1)
        for doc, meta, dist in zip(results['documents'][0], results['metadatas'][0], results['distances'][0]):
            if meta is None:
                meta = {}
            meta['distance'] = dist
            docs.append(Document(page_content=doc, metadata=meta))
        return docs
    
    def list_documents(self) -> list[str]:
        metadatas = self.dbCollection.get(include=["metadatas"])["metadatas"]
        documents = []
        for meta in metadatas:
            if meta and "source" in meta:
                # Extract filename without path and extension
                source_path = meta["source"]
                filename = os.path.basename(source_path)
                name_only = os.path.splitext(filename)[0]
                documents.append(name_only)
        return sorted(set(documents))