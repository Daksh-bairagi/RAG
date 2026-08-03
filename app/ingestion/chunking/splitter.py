import logfire
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(text: str, chunk_size: int = 1500, chunk_overlap: int = 200) -> list[str]:
    """
    Split text with a recursive character strategy.

    It tries paragraph, line, sentence, and word boundaries before falling
    back to raw characters, which keeps chunks more stable than a simple
    paragraph accumulator.
    """
    with logfire.span(
        "Text Chunking",
        text_length=len(text),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    ):
        if not text.strip():
            return []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]
        logfire.info("Generated text chunks", chunk_count=len(chunks))
        return chunks
