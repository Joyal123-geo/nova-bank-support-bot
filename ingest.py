"""Load the knowledge base, chunk it, embed it and store it in Chroma.

Usage:
    python ingest.py             # full ingest (downloads the embedding model on first run)
    python ingest.py --dry-run   # parse + chunk only, no embeddings, prints stats
"""
import argparse
import json
import re

import config


# ---------- 1. Load ----------
def parse_front_matter(text: str):
    """Split a '---' YAML-style header from the body. Simple key: value pairs only."""
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.DOTALL)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, m.group(2)


def load_documents():
    docs = []
    for path in sorted(config.DATA_DIR.glob("*.md")):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        # drop the leading "# Title" line; the title is prepended to every chunk instead
        body = re.sub(r"^\s*#\s+.*\n", "", body, count=1).strip()
        meta.setdefault("id", path.stem)
        meta.setdefault("title", path.stem)
        docs.append({"meta": meta, "body": body})
    return docs


# ---------- 2. Chunk ----------
def chunk_body(body: str):
    """Pack paragraph/list/table blocks into chunks of up to MAX_CHARS.

    Splitting on blank lines keeps tables and bullet lists intact. If a chunk
    has to be split, the last block is repeated in the next one when it is short.
    """
    blocks = [b.strip() for b in re.split(r"\n\s*\n", body) if b.strip()]
    chunks, current = [], []
    for block in blocks:
        size = sum(len(b) for b in current) + 2 * len(current)
        if current and size + len(block) > config.MAX_CHARS:
            chunks.append("\n\n".join(current))
            last = current[-1]
            current = [last] if len(last) <= config.OVERLAP_MAX_CHARS else []
        current.append(block)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def build_chunks(docs):
    out = []
    for d in docs:
        m = d["meta"]
        for i, text in enumerate(chunk_body(d["body"])):
            out.append({
                "id": f"{m['id']}::{i}",
                # the title gives the embedding model context, e.g. "Charges schedule 2026"
                "text": f"{m['title']}\n\n{text}",
                "metadata": {
                    "doc_id": m["id"],
                    "title": m["title"],
                    "category": m.get("category", ""),
                    "last_updated": m.get("last_updated", ""),
                    "status": m.get("status", "active"),
                    "chunk_index": i,
                },
            })
    return out


# ---------- 3. Embed + store ----------
def store(chunks):
    import chromadb
    from sentence_transformers import SentenceTransformer

    print(f"Loading embedding model {config.EMBED_MODEL} ...")
    model = SentenceTransformer(config.EMBED_MODEL)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True,
                              batch_size=32, show_progress_bar=True).tolist()

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:  # rebuild from scratch so re-running ingest never creates duplicates
        client.delete_collection(config.COLLECTION)
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(ids=[c["id"] for c in chunks], documents=texts,
            embeddings=embeddings, metadatas=[c["metadata"] for c in chunks])
    print(f"Stored {col.count()} chunks in {config.CHROMA_DIR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="parse and chunk only")
    args = ap.parse_args()

    docs = load_documents()
    chunks = build_chunks(docs)

    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    lengths = [len(c["text"]) for c in chunks]
    active = sum(c["metadata"]["status"] == "active" for c in chunks)
    print(f"{len(docs)} documents -> {len(chunks)} chunks "
          f"({active} active, {len(chunks) - active} archived)")
    print(f"chunk length: min {min(lengths)}, avg {sum(lengths)//len(lengths)}, max {max(lengths)} chars")

    if args.dry_run:
        print("Dry run: skipping embeddings.")
        return
    store(chunks)


if __name__ == "__main__":
    main()
