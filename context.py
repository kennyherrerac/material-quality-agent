import pandas as pd
from openai import OpenAI

# Module-level constants
REFERENCE_DATA_PATH = "reference_data.csv"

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

