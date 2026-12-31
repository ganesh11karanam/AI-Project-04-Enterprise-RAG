from pathlib import Path
from pypdf import PdfReader
from docx import Document


def load_pdf(file_path):
    """Extract text from a PDF document."""

    reader = PdfReader(file_path)

    text = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text()

        if page_text:
            text.append(page_text)

    return "\n".join(text)


def load_docx(file_path):
    """Extract text from a Word document."""

    document = Document(file_path)

    paragraphs = []

    for paragraph in document.paragraphs:

        if paragraph.text.strip():
            paragraphs.append(paragraph.text)

    return "\n".join(paragraphs)


def load_txt(file_path):
    """Extract text from a UTF-8 text document."""

    return Path(file_path).read_text(
        encoding="utf-8-sig"
    )


def load_document(file_path):

    """Identify file type and extract its content."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".docx":
        return load_docx(file_path)

    elif extension == ".txt":
        return load_txt(file_path)

    else:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )