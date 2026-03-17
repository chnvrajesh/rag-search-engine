from utils.VectorDBManager import DBManager
from utils.DocumentProcessor import DocumentProcessor
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os


class MyRagClient:
    def __init__(self):
        self.db_manager = DBManager()
        self.document_processor = DocumentProcessor()
        load_dotenv()

        groq_key = os.getenv("GROQ_KEY")
        self.groq_client = ChatGroq(api_key=groq_key, model="llama-3.1-8b-instant", temperature=0.2)

    def ingest(self, path: str):
        chunks = self.document_processor.readAndChunkDocument(path)
        self.document_processor.embedAndStoreDocuments(chunks)    
    
    def query(self, query, top_k=10) -> dict:
        retrievedDocs = self.db_manager.query_documents(query, top_k)
        result = self.generate_answer(query, retrievedDocs)
        print(f"Answer: {result['answer']}\nDistance: {result['distance']}")
        return result
    
    def generate_answer(self, query: str, retrieved_docs: list[Document]) -> dict:
        distance = retrieved_docs[0].metadata.get("distance", None) if retrieved_docs else None
        context1 = "\n\n".join([doc.page_content for doc in retrieved_docs])
        print(f"Generating answer with context:\n{context1}\n---\nQuery: {query}")
        prompt = """Context:
        {context}
        Question: {query}
        Answer:""".strip()
        response = self.groq_client.invoke(prompt.format(context=context1, query=query))
        return {"answer": response.content.strip(), "distance": distance}