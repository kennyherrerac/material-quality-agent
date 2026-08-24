import json
from context import client, SYSTEM_PROMPT
from tools import tools, find_potential_duplicates
import pandas as pd
import gradio as gr


def review_description(user_input: str) -> dict:
    # Start the conversation: system instructions + the user's material description
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input}
    ]

    # First call to the model: it sees the tools available (via `tools=`)
    # and decides whether to answer directly or request a tool call first
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=tools
    )

    # response.choices is a list because the API *can* return multiple
    # alternative completions if you ask for more than one (n=2, etc).
    # We only ever request one, so choices[0] is always "the" response.
    # .message is the actual assistant turn: role, content, and/or tool_calls.
    message = response.choices[0].message

    # If tool_calls is non-empty, the model wants data before it can answer
    # (e.g. it needs find_potential_duplicates results before finalizing)
    if message.tool_calls:
        # Add the model's own turn (the tool request) to the conversation
        # history, so the API has a complete record of what happened
        messages.append(message)

        # A single turn can request multiple tool calls at once,
        # so we loop through all of them (even though you currently
        # only have one tool defined)
        for tool_call in message.tool_calls:
            # tool_call.function.arguments arrives as a JSON *string*
            # (that's the wire format), so json.loads() turns it into
            # an actual Python dict we can use as keyword arguments
            args = json.loads(tool_call.function.arguments)

            # Actually run our real Python function with those arguments
            result = find_potential_duplicates(**args)

            # Feed the result back into the conversation as a "tool" message.
            # tool_call_id links this result to the specific call the model
            # made, which matters if there were multiple tool calls at once.
            # content must be a string, so json.dumps() converts our
            # Python list of dicts into a JSON string the model can read.
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result)
            })

        # Now that ALL tool results are in `messages` (loop has finished),
        # call the model again so it can read the results and give its
        # real, final answer instead of another tool request
        final_response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools
        )
        message = final_response.choices[0].message

    # By now, `message` is guaranteed to be a direct answer, not a tool
    # request — either because the model never needed a tool (skipped the
    # `if` block entirely), or because we just handled the tool round-trip
    # above. Our system prompt demands JSON-only output, so json.loads()
    # parses that string into a real Python dict for the caller to use.
    return json.loads(message.content)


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

if __name__ == "__main__":
    demo.launch()