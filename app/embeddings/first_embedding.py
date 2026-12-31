from pathlib import Path
from app.ingestion.document_loader import load_document

documents = [
    "Employee_Leave_Policy.txt",
    "Employee_Leave_Policy.pdf",
    "Employee_Payroll_Policy.docx"
]

for filename in documents:

    file_path = Path("data/documents") / filename

    print("\n" + "=" * 60)
    print("DOCUMENT:", filename)
    print("=" * 60)

    content = load_document(file_path)

    print(content[:500])

    assert len(content.strip()) > 0

    print("\nSTATUS: EXTRACTION SUCCESSFUL")