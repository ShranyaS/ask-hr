"""The three tools the agent can call: search_policy, calculate_leave and raise_hr_ticket."""

import csv
from datetime import date, datetime

import chromadb
from sentence_transformers import SentenceTransformer

from ingest import BASE_DIR, COLLECTION_NAME, DB_DIR, EMBEDDING_MODEL

TOP_K = 4
MIN_SCORE = 0.27  # chosen with test_threshold.py
LEAVE_DAYS_PER_MONTH = 2  # Leave Policy 2.1
TICKETS_FILE = BASE_DIR / "tickets.csv"

# Loaded once, when this file is imported, because loading the model is slow.
model = SentenceTransformer(EMBEDDING_MODEL)
collection = chromadb.PersistentClient(path=str(DB_DIR)).get_collection(COLLECTION_NAME)


def search_policy(query: str, min_score: float = MIN_SCORE) -> list:
    """Return up to 4 policy chunks closest in meaning to the query, best match first.

    Chunks scoring below min_score are dropped, so the list is empty if nothing is close.
    """
    results = collection.query(
        query_embeddings=[model.encode(query).tolist()],
        n_results=TOP_K,
    )
    # Chroma returns one list per query. We sent one query, so we take item [0].
    chunks = []
    for text, metadata, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        score = 1 - distance  # cosine distance to similarity: 1 means same meaning
        if score >= min_score:
            chunks.append({
                "text": text,
                "source": metadata["source"],
                "section": metadata["section"],
                "score": round(score, 3),
            })
    return chunks


def calculate_leave(joining_date: str, leaves_taken: float) -> dict:
    """Work out the leave balance today. joining_date must look like 2026-03-01."""
    try:
        joined = date.fromisoformat(joining_date)
        taken = float(leaves_taken)
    except (TypeError, ValueError):
        return {"error": "joining_date must be YYYY-MM-DD and leaves_taken must be a number"}

    today = date.today()
    if joined > today:
        return {"error": "joining_date is in the future"}
    if taken < 0:
        return {"error": "leaves_taken cannot be negative"}

    months = (today.year - joined.year) * 12 + (today.month - joined.month)
    if today.day < joined.day:
        months -= 1  # the current month is not complete yet

    earned = months * LEAVE_DAYS_PER_MONTH
    return {
        "completed_months": months,
        "leave_earned": earned,
        "leave_taken": taken,
        "leave_balance": max(0, earned - taken),
    }


def raise_hr_ticket(employee_name: str, question: str) -> dict:
    """Add a row to tickets.csv and return the new ticket ID."""
    if not employee_name.strip() or not question.strip():
        return {"error": "employee_name and question are both required"}

    rows = []
    if TICKETS_FILE.exists():
        with open(TICKETS_FILE, newline="", encoding="utf-8") as file:
            rows = list(csv.reader(file))

    # The first row is the header. The next number is one more than the last ticket's.
    number = int(rows[-1][0].removeprefix("HR-")) + 1 if len(rows) > 1 else 1
    ticket_id = f"HR-{number:04d}"
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    try:
        with open(TICKETS_FILE, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if not rows:
                writer.writerow(["ticket_id", "created_at", "employee_name", "question"])
            writer.writerow([ticket_id, created_at, employee_name.strip(), question.strip()])
    except PermissionError:
        return {"error": "ticket not saved: tickets.csv is open in another program"}
    return {"ticket_id": ticket_id}


if __name__ == "__main__":
    for chunk in search_policy("how many sick days"):
        print(chunk["source"], "|", chunk["section"])
    print(calculate_leave("2026-03-01", 4))
