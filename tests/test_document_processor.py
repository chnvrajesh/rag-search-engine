from utils.DocumentProcessor import DocumentProcessor
from utils.VectorDBManager import DBManager
from utils.MyRagClient import MyRagClient

if __name__ == "__main__":
    myRagClient = MyRagClient()

    myRagClient.ingest("C:\\Projects\\Python\\rag-search-engine\\data\\Java-8-Features.pdf")
    response = myRagClient.query("What are the new features in Java 8?", top_k=5)
    print(response)
    # Replace 'data/sample.pdf' with the path to your sample file or directory
    #sample_path = "C:\\Projects\\Python\\rag-search-engine\\data\\Java-8-Features.pdf"
    #chunks = processor.processDocument(sample_path)
    #print(f"Number of chunks: {len(chunks)}")
    #chunks.d
    # for i, chunk in enumerate(chunks[:3]):  # Print first 3 chunks as example
    #     print(f"Chunk {i+1}:\n{chunk}\n---")
