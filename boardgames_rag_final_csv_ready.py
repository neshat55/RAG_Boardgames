import pandas as pd

# -----------------------------
# Helpers
# -----------------------------
def merge_binary_flags_to_text(df_flags: pd.DataFrame, id_col: str, out_col: str, prefix_to_remove: str | None = None):
    """
    Convert a wide binary-flag table into a compact 2-column table:
      [id_col, out_col]
    where out_col is a comma-separated list of activated flag names (value==1).

    Assumptions:
    - id_col exists
    - all other columns are binary 0/1
    """
    flag_cols = [c for c in df_flags.columns if c != id_col]

    def row_to_text(row):
        items = []
        for c in flag_cols:
            if row[c] == 1:
                name = c
                if prefix_to_remove:
                    name = name.replace(prefix_to_remove, "")
                items.append(name)
        return ", ".join(items)

    out = df_flags[[id_col]].copy()
    out[out_col] = df_flags.apply(row_to_text, axis=1)
    return out


def safe_str_series(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str)


# -----------------------------
# 1) Load main (cleaned) dataset
# -----------------------------
df = pd.read_csv("games2.csv")  # your cleaned master file (must contain game_id)

# -----------------------------
# 2) Build "categories" from Cat:* columns (in df itself)
# -----------------------------
category_columns = [
    "Cat:Thematic",
    "Cat:Strategy",
    "Cat:War",
    "Cat:Family",
    "Cat:CGS",
    "Cat:Abstract",
    "Cat:Party",
    "Cat:Childrens",
]
df["description"] = (
    df["description"].fillna("").astype(str)
      .str.replace(r"\s+", " ", regex=True)
      .str.strip()
)

# only keep the ones that really exist (prevents crashes if one is missing)
category_columns = [c for c in category_columns if c in df.columns]

def categories_from_row(row):
    cats = []
    for c in category_columns:
        if row[c] == 1:
            cats.append(c.replace("Cat:", ""))
    return ", ".join(cats)

df["categories"] = df.apply(categories_from_row, axis=1)

# drop Cat:* columns after merging
if category_columns:
    df = df.drop(columns=category_columns)

# -----------------------------
# 3) Load flag tables
# -----------------------------
dfsub  = pd.read_csv("subcategories.csv")
dftheme = pd.read_csv("themes.csv")
dfmech = pd.read_csv("mechanisms.csv")
dfpub = pd.read_csv("publishers_reduced.csv")
dfdes = pd.read_csv("designers_reduced.csv")

# -----------------------------
# 4) Convert binary flag tables -> single text columns
# -----------------------------
sub_text   = merge_binary_flags_to_text(dfsub,  id_col="game_id", out_col="sub_categories")
theme_text = merge_binary_flags_to_text(dftheme, id_col="game_id", out_col="themes")
mech_text  = merge_binary_flags_to_text(dfmech, id_col="game_id", out_col="mechanisms")
pub_text   = merge_binary_flags_to_text(dfpub, id_col="game_id", out_col="publishers")
des_text   = merge_binary_flags_to_text(dfdes, id_col="game_id", out_col="designers")
# -----------------------------
# 5) Merge into master df (LEFT join keeps all games)
# -----------------------------
df = df.merge(sub_text,   on="game_id", how="left")
df = df.merge(theme_text, on="game_id", how="left")
df = df.merge(mech_text,  on="game_id", how="left")
df = df.merge(pub_text,   on="game_id", how="left")
df = df.merge(des_text,   on="game_id", how="left")


# fill blanks
for col in ["sub_categories", "themes", "mechanisms","publishers", "designers"]:
    if col in df.columns:
        df[col] = df[col].fillna("")
# -----------------------------
# 6) Build combinedText for RAG (single field to embed)
# -----------------------------
def col_or_blank(colname: str) -> pd.Series:
    return safe_str_series(df[colname]) if colname in df.columns else pd.Series([""] * len(df))

df["combinedText"] = (
    "Game: " + col_or_blank("name") + "\n"
    + "Year: " + col_or_blank("year_published") + "\n"
    + "Description: " + col_or_blank("description") + "\n"
    + "Categories: " + col_or_blank("categories") + "\n"
    + "Subcategories: " + col_or_blank("sub_categories") + "\n"
    + "Themes: " + col_or_blank("themes") + "\n"
    + "Mechanisms: " + col_or_blank("mechanisms") + "\n"
    + "Players: " + col_or_blank("min_players") + "–" + col_or_blank("max_players") + "\n"
    + "Playtime: " + col_or_blank("min_playtime") + "–" + col_or_blank("max_playtime") + " minutes\n"
    + "Minimum Age: " + col_or_blank("min_age") + "+\n"
    + "Complexity (weight): " + col_or_blank("game_weight") + "\n"
    + "Expansions: " + col_or_blank("NumExpansions") + "\n"
    + "Average Rating: " + col_or_blank("AvgRating") + " (" + col_or_blank("NumUserRatings") + " ratings)\n"
    + "Publisher: " + col_or_blank("publishers") + "\n"
    + "Designer: " + col_or_blank("designers")
).str.strip()

# -----------------------------
# 7) Save final
# -----------------------------
out_path = "boardgames_rag_final.csv"
df.to_csv(out_path, index=False)

print("✅ Saved:", out_path)
print("Rows:", len(df), "| Columns:", len(df.columns))
print("\n--- combinedText sample (first 20 lines) ---")
print("\n".join(df["combinedText"].iloc[0].splitlines()[:20]))
