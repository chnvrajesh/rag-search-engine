
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, UnstructuredExcelLoader, UnstructuredWordDocumentLoader, CSVLoader, TextLoader, WebBaseLoader
from langchain_core.documents import Document
import os
from utils.EmbeddingManager import EmbeddingManager
from utils.VectorDBManager import DBManager

class DocumentProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 250):
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedding_manager = EmbeddingManager()
        self.db_manager = DBManager()

    def readAndChunkDocument(self, path: str) -> list[Document]:
        if os.path.isdir(path):
            all_chunks_docs = []
            for root, _, files in os.walk(path):
                for file in files:
                    file_path = os.path.join(root, file)
                    try:
                        chunks = self.readAndChunkDocument(file_path)
                        all_chunks_docs.extend(chunks)
                    except ValueError:
                        continue  # skip unsupported files
            return all_chunks_docs
        else:
            # Check if path is a URL
            if path.startswith("http://") or path.startswith("https://"):
                loader = WebBaseLoader(path)
            else:
                ext = os.path.splitext(path)[1].lower()
                if ext == ".pdf":
                    loader = PyPDFLoader(path)
                elif ext in [".xls", ".xlsx"]:
                    loader = UnstructuredExcelLoader(path)
                elif ext in [".doc", ".docx"]:
                    loader = UnstructuredWordDocumentLoader(path)
                elif ext == ".csv":
                    loader = CSVLoader(path)
                elif ext == ".txt":
                    loader = TextLoader(path)
                else:
                    raise ValueError(f"Unsupported file type: {ext}")
            documents = loader.load()
            all_chunks_docs = []
            for doc in documents:
                chunks = self.text_splitter.split_text(doc.page_content)
                chunkDocs = [Document(
                                page_content=chunk, 
                                metadata= doc.metadata if isinstance(doc.metadata, dict) else {}) for idx, chunk in enumerate(chunks)   ]
                                # metadata={
                                #     "source": path, 
                                #     "page": doc.metadata.get("page", None),
                                #     "chunk_index": idx,
                                #     "title": doc.metadata.get("title", None)
                                #     }) for idx, chunk in enumerate(chunks)]
                all_chunks_docs.extend(chunkDocs)
            return all_chunks_docs

    def embedAndStoreDocuments(self, chunks: list[Document]):
        embeddings = [self.embedding_manager.encode(chunk.page_content) for chunk in chunks]
        self.db_manager.add_documents(chunks, embeddings)

    def storeDocumentsInDB(self, chunks: list[Document]):
        self.db_manager.add_documents(chunks)