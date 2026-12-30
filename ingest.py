"""Load the policy documents, split them into chunks, embed them and store them in ChromaDB."""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "docs"
DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "hr_policies"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_WORDS = 400
OVERLAP_WORDS = 50


def split_into_sections(text):
    """Split a policy into its title and a list of (section heading, section text)."""
    title = ""
    sections = []
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith(("## ", "### ")):
            sections.append((line.lstrip("# ").strip(), []))
        elif sections:
            sections[-1][1].append(line)

    sections = [(heading, "\n".join(lines).strip()) for heading, lines in sections]
    # A main heading like "2. Your leave days" has no text of its own, so drop it.
    return title, [(heading, body) for heading, body in sections if body]


def split_long_text(text):
    """Return the text whole, or in 400-word pieces that overlap by 50 words."""
    words = text.split()
    if len(words) <= CHUNK_WORDS:
        return [text]

    pieces = []
    start = 0
    while True:
        pieces.append(" ".join(words[start:start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):
            return pieces
        start += CHUNK_WORDS - OVERLAP_WORDS


def main():
    files = sorted(DOCS_DIR.glob("*.md"))
    if not files:
        raise SystemExit(f"No .md files found in {DOCS_DIR}")

    model = SentenceTransformer(EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=str(DB_DIR))

    # Start from an empty collection, so a second run doesn't leave old chunks behind.
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}}
    )

    for file in files:
        title, sections = split_into_sections(file.read_text(encoding="utf-8"))
        texts = []
        metadatas = []
        for heading, body in sections:
            for piece in split_long_text(body):
                texts.append(f"{title}, section {heading}\n{piece}")
                metadatas.append({"source": file.name, "section": heading})

        if not texts:
            print(f"{file.name}: 0 chunks, no '## ' headings with text found")
            continue

        collection.add(
            ids=[f"{file.stem}-{i}" for i in range(len(texts))],
            documents=texts,
            embeddings=model.encode(texts).tolist(),
            metadatas=metadatas,
        )
        print(f"{file.name}: {len(texts)} chunks stored")

    print(f"Total: {collection.count()} chunks in {DB_DIR.name}")


if __name__ == "__main__":
    main()
