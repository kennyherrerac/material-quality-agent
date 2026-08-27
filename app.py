import json
from context import SYSTEM_PROMPT
from tools import find_potential_duplicates
import pandas as pd
import gradio as gr
from agents import Agent, Runner, trace

agent = Agent(
    name="Material Quality Agent",
    instructions=SYSTEM_PROMPT,
    tools=[find_potential_duplicates],
    model="gpt-4o-mini",
)

def review_description(user_input: str) -> dict:
    with trace("Material description review"):
        result = Runner.run_sync(agent, user_input, max_turns=4)
    return json.loads(result.final_output)

def process_csv(input_csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(input_csv_path)

    results = []
    for _, row in df.iterrows():
        review = review_description(row["material_description"])

        # Flatten issues into one readable string
        issues_str = "; ".join(
            f"{issue['type']}: {issue['detail']}" for issue in review["issues"]
        )

        # Flatten potential duplicates into one readable string
        duplicates_str = "; ".join(
            f"{dup['material_id']} ({dup['similarity']:.2f})"
            for dup in review["potential_duplicates"]
        )

        result = {
            "material_id": row["material_id"],
            "original_description": row["material_description"],
            "issues": issues_str,
            "potential_duplicates": duplicates_str,
            "clean_version": review["clean_version"]
        }
        results.append(result)

    return pd.DataFrame(results)


def save_results_to_csv(results_df: pd.DataFrame, output_path: str = "review_results.csv") -> str:
    """
    Save the results DataFrame to a CSV file and return the file path.
    """
    results_df.to_csv(output_path, index=False)
    return output_path


def handle_upload(uploaded_file) -> str:
    """
    Gradio callback: takes an uploaded CSV, processes it, returns
    the path to a downloadable results CSV.
    """
    results_df = process_csv(uploaded_file.name)
    output_path = save_results_to_csv(results_df)
    return output_path

demo = gr.Interface(
    fn=handle_upload,
    inputs=gr.File(label="Upload material descriptions CSV", file_types=[".csv"]),
    outputs=gr.File(label="Download review results"),
    title="Material Description Quality Agent",
    description="Upload a CSV with a 'material_description' column to check for typos, abbreviation issues, and potential duplicates."
)


demo.launch()