from pathlib import Path
from app.ingestion.document_loader import load_document

# Define document location
file_path = Path(
    "data/documents/Employee_Leave_Policy.txt"
)

# Load document
content = load_document(file_path)

# Display extracted content
print("\nDOCUMENT LOADED SUCCESSFULLY")

print("\nExtracted Content:")
print(content)

# Validate extracted content
assert "EMPLOYEE LEAVE POLICY" in content
assert "Employees can apply for leave" in content
assert "Managers are responsible" in content

print("\nVALIDATION: PASSED")