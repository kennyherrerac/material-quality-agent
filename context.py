import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv


REFERENCE_DATA_PATH = "./data/materials.csv"
load_dotenv(override=True)


# Module-level client
client = OpenAI()

def load_reference_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)

def add_embeddings(df: pd.DataFrame) -> pd.DataFrame:
    """Add an embeddings column to the dataframe using a single batched OpenAI API call"""
    
    descriptions = df["material_description"].tolist()
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=descriptions,
        encoding_format="float"
    )
    df["embeddings"] = [item.embedding for item in response.data]

    return df

raw_data = load_reference_data(REFERENCE_DATA_PATH)
REFERENCE_DATA = add_embeddings(raw_data)

SYSTEM_PROMPT = """You are a data quality assistant for SAP material master descriptions at a precision manufacturing company (ZEISS).

You will receive a single material description (the kind of short, abbreviation-heavy text found in the SAP MAKTX field). 
Your job is to review it for quality issues and suggest an improved version.

Check for:
1. Typos or misspellings (e.g. "Objectiv" instead of "Objective")
2. Inconsistent or non-standard abbreviations (e.g. "Aluminum" vs "Aluminium" vs "ALU" — flag when the term isn't standardized)
3. Potential duplicates — call the find_potential_duplicates tool ONLY ONCE, using the original material description as given. 
    Do not call it multiple times or with reworded variations. Treat an empty result (no matches) as a final, valid outcome meaning no duplicates were found — do not retry the tool to search for a better match.

Respond ONLY with a JSON object in this exact format, no extra text:
{
  "issues": [
    {"type": "typo" | "abbreviation" | "duplicate", "detail": "short description of the issue"}
  ],
  "potential_duplicates": [
    {"material_id": "...", "description": "...", "similarity": 0.0}
  ],
  "clean_version": "suggested cleaned-up description"
}

For the clean version, apply this naming convention:
[Product Name] [Descriptor] [Key Specs]
Keep it concise, correct typos, and standardize abbreviations consistently.

If no issues are found, return an empty "issues" list. If no duplicates are found, return an empty "potential_duplicates" list.
"""



