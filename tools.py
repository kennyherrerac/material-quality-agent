from pandas.tseries.offsets import YearBegin
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from context import REFERENCE_DATA, client
from agents import function_tool
import json

@function_tool
def find_potential_duplicates(description: str, threshold: float = 0.85) -> str:
    """Search existing SAP material master reference data for descriptions that are semantically similar to the given material description, using embedding-based similarity. 
        Use this to check whether a new or edited material description likely duplicates an existing material before finalizing a review. 
        Returns a list of candidate matches with their material_id, description, and similarity score."""
    print(f"[TOOL CALLED] description={description!r} threshold={threshold}")

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=description,
        encoding_format="float"
    )
    new_embedding = response.data[0].embedding

    reference_matrix = np.vstack(REFERENCE_DATA["embeddings"].tolist())
    scores = cosine_similarity(np.array(new_embedding).reshape(1, -1), reference_matrix)[0]

    matches = []
    for score, material_id, ref_description in zip(scores, REFERENCE_DATA["material_id"], REFERENCE_DATA["material_description"]):
        if score > threshold:
            matches.append({
                "material_id": str(material_id),
                "description": str(ref_description),
                "score": float(score)
            })

    print(f"[TOOL RESULT] {len(matches)} matches: {matches}")

    if not matches:
        return "No potential duplicates found."
    return json.dumps(matches)