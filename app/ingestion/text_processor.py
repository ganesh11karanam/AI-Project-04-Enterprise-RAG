import re


def clean_text(text):
    """Clean extracted document text."""

    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def recursive_chunk_text(text, chunk_size=300, overlap=50):
    """Split text recursively using meaningful text boundaries."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size"
        )

    separators = ["\n\n", "\n", ". ", " ", ""]

    def split_text(text, separators):

        if len(text) <= chunk_size:
            return [text] if text.strip() else []

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator:
            parts = text.split(separator)
        else:
            parts = list(text)

        chunks = []
        current_chunk = ""

        for part in parts:

            candidate = (
                current_chunk + separator + part
                if current_chunk else part
            )

            if len(candidate) <= chunk_size:
                current_chunk = candidate

            else:

                if current_chunk:
                    chunks.append(current_chunk)

                if len(part) > chunk_size and remaining_separators:
                    chunks.extend(
                        split_text(part, remaining_separators)
                    )
                    current_chunk = ""

                else:
                    current_chunk = part

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    # Generate initial chunks
    raw_chunks = split_text(text, separators)

    # Add word-boundary-aware overlap
    final_chunks = []

    for index, chunk in enumerate(raw_chunks):

        if index == 0:
            final_chunks.append(chunk.strip())

        else:
            previous_chunk = raw_chunks[index - 1]

            if overlap > 0:

                start_position = max(
                    0, len(previous_chunk) - overlap
                )

                # Move to the next complete word
                while (
                    start_position < len(previous_chunk)
                    and not previous_chunk[start_position].isspace()
                    and start_position > 0
                ):
                    start_position += 1

                overlap_text = previous_chunk[
                    start_position:
                ].strip()

            else:
                overlap_text = ""

            combined_chunk = (
                overlap_text + " " + chunk
                if overlap_text else chunk
            )

            final_chunks.append(combined_chunk.strip())

    return final_chunks