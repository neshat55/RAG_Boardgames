"""
RAG-ready preprocessing for boardgames_rag_final.csv

Outputs:
  1) rag_documents.csv          -> minimal (game_id, rag_text) for embedding
  2) rag_metadata.csv           -> structured metadata for filtering/ranking

Notes:
- We embed ONLY `rag_text` (semantic fields).
- We keep numeric/statistical columns as metadata (for filters + ranking), not for embedding.
"""

import pandas as pd
import numpy as np

# low_memory=False avoids dtype inference in chunks (more deterministic)
df = pd.read_csv("boardgames_rag_final.csv", low_memory=False)

# Minimal embedding input: (game_id, rag_text)
# This is what we embed and store in the vector database.

OUT_DOCS = "rag_documents.csv"
df[["game_id", "combinedText"]].to_csv(OUT_DOCS, index=False, encoding="utf-8")
print("Saved:", OUT_DOCS)

# Metadata table for filtering/ranking (kept OUTSIDE embeddings)
META_COLS = [
    "game_id",
    "year_published",
    "min_players", "max_players",
    "playing_time", "min_playtime", "max_playtime",
    "ComAgeRec", "min_age",
    "game_weight",
    "AvgRating", "NumUserRatings",
    "NumExpansions",
]
META_COLS = [c for c in META_COLS if c in df.columns]

OUT_META = "rag_metadata.csv"
df[META_COLS].to_csv(OUT_META, index=False, encoding="utf-8")
print("Saved:", OUT_META)

print("\nDone. Next step: embed rag_documents.csv and store vectors + metadata in your vector DB.")