from pathlib import Path

from app.ingestion.document_loader import load_document
from app.ingestion.text_processor import clean_text, chunk_text


# Load the original HR document
file_path = Path(
    "data/documents/Employee_Leave_Policy.txt"
)

text = load_document(file_path)

# Clean extracted content
cleaned_text = clean_text(text)

# Generate chunks
chunks = chunk_text(
    cleaned_text,
    chunk_size=150,
    overlap=30
)

print("\nORIGINAL TEXT LENGTH:", len(text))

print("CLEANED TEXT LENGTH:", len(cleaned_text))

print("TOTAL CHUNKS:", len(chunks))

for index, chunk in enumerate(chunks, start=1):

    print("\n" + "=" * 50)

    print("CHUNK:", index)

    print(chunk)

# Validation
assert len(cleaned_text) > 0
assert len(chunks) > 0

print("\nTEXT PROCESSING VALIDATION: PASSED")