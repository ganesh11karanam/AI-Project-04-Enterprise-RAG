from pathlib import Path
import chromadb

from app.ingestion.document_loader import load_document
from app.ingestion.text_processor import clean_text, recursive_chunk_text
from app.embeddings.embedding_service import EmbeddingService


class IngestionService:

    def __init__(self):

        self.embedding_service = EmbeddingService()

        self.client = chromadb.PersistentClient(
            path="./vector_store"
        )

        self.collection = self.client.get_or_create_collection(
            name="enterprise_documents",
            metadata={"hnsw:space": "cosine"}
        )

    def ingest_document(self, file_path):

        file_path = Path(file_path)

        # Step 1: Extract document text
        text = load_document(file_path)

        # Step 2: Clean text
        cleaned_text = clean_text(text)

        # Step 3: Generate chunks
        chunks = recursive_chunk_text(
    cleaned_text,
    chunk_size=300,
    overlap=50
)

        # Step 4: Generate embeddings
        embeddings = self.embedding_service.generate_embeddings(
            chunks
        )

        # Step 5: Generate unique chunk IDs
        document_ids = [
    f"{file_path.stem}_{file_path.suffix.lstrip('.').lower()}_chunk_{index + 1}"
    for index in range(len(chunks))
]
        # Step 6: Generate metadata
        metadatas = [
            {
                "source": file_path.name,
                "chunk_number": index + 1,
                "file_type": file_path.suffix.lower()
            }
            for index in range(len(chunks))
        ]

        # Step 7: Insert into ChromaDB
        self.collection.upsert(
            ids=document_ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return {
            "source": file_path.name,
            "total_chunks": len(chunks),
            "status": "SUCCESS"
        }