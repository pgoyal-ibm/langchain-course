import os
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore

EMBEDDING_MODEL = "rjmalagon/gte-qwen2-1.5b-instruct-embed-f16:latest"

def main():
    print("Hello from langchain-course!")
    
    print("Loading document...")
    loader = TextLoader("mediumblog1.txt", autodetect_encoding=True)
    document = loader.load()
    
    print("Splitting...")
    text_splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=0
    )
    texts = text_splitter.split_documents(document)
    print(f"Created {len(texts)} chunks.")

    print("Ingesting...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    PineconeVectorStore.from_documents(texts, embeddings, index_name=os.environ["INDEX_NAME"])

    print("Finish!")


if __name__ == "__main__":
    main()
