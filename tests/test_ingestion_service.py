from pathlib import Path

from app.ingestion.ingestion_service import IngestionService

service = IngestionService()

documents_folder = Path("data/documents")

for file_path in documents_folder.iterdir():

    if file_path.suffix.lower() not in [".pdf", ".docx", ".txt"]:
        continue

    result = service.ingest_document(file_path)

    print("\nDOCUMENT INGESTION RESULT")

    print("Source:", result["source"])

    print("Total Chunks:", result["total_chunks"])

    print("Status:", result["status"])


print("\nTOTAL CHUNKS IN CHROMADB:", service.collection.count())