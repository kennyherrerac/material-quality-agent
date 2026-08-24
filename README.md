# Material Description Quality Agent

An agent that reviews SAP material master descriptions (the kind of short, abbreviation-heavy text found in the `MAKTX` field) for quality issues. Upload a CSV of descriptions, get back a CSV with flagged typos, inconsistent abbreviations, potential duplicates, and a suggested clean version for each row.

## What it does

1. You upload a CSV containing a `material_description` column.
2. For each row, the agent:
   - Checks the text for typos and non-standardized abbreviations (e.g. "Aluminum" vs "Aluminium" vs "ALU").
   - Checks whether the description is a likely duplicate of an existing material, using embedding similarity against a reference dataset.
   - Suggests a cleaned-up version of the description following the naming convention `[Product Name] [Descriptor] [Key Specs]`.
3. You get back a CSV with one row per input description, containing the issues found, any potential duplicate matches, and the suggested clean version.

## Project structure

```
material_quality_agent/
├── app.py              # Orchestration: single-item review, batch processing, Gradio UI
├── context.py           # Setup: OpenAI client, system prompt, reference data + embeddings
├── tools.py             # The one real tool: find_potential_duplicates + its schema
├── data/
│   └── materials.csv    # Reference dataset the duplicate check compares against
├── requirements.txt
└── .env                 # OPENAI_API_KEY (not committed)
```

## Module by module

### `context.py` — setup and state

This module holds everything that needs to exist *before* any request is handled:

- **`client`** — the OpenAI client instance, shared by every function that needs to call the API.
- **`SYSTEM_PROMPT`** — the instructions given to the model on every call: what to check for, that it must use the duplicate-check tool, and the exact JSON shape it must respond with.
- **`load_reference_data()`** — reads `data/materials.csv` into a DataFrame.
- **`add_embeddings()`** — takes that DataFrame and adds an `embeddings` column, one vector per material description, computed with a single batched call to OpenAI's embeddings API.
- **`REFERENCE_DATA`** — the result of running the two functions above once, at import time (`REFERENCE_DATA = add_embeddings(load_reference_data(...))`). Because this runs when the module is first imported, the reference embeddings are computed **once at startup**, not on every request.

### `tools.py` — the agent's one real capability

This is the only module that defines a *tool* the LLM can call. Everything else the agent does (spotting typos, judging abbreviations, drafting a clean version) is handled by the LLM's own language understanding, guided by the system prompt — no code needed for that part. Duplicate detection is different: it requires real computation against real data, which an LLM can't do on its own, so it needs an actual Python function.

**`find_potential_duplicates(description, threshold=0.7)`**
1. Embeds the input description (one API call).
2. Stacks the reference embeddings into a 2D array and computes cosine similarity between the new embedding and every reference embedding.
3. Returns every reference material scoring above `threshold`, with its `material_id`, `description`, and similarity score.

**The tool schema** — a separate block in the same file, describing the function to the LLM in the format the OpenAI API expects:

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "find_potential_duplicates",
            "description": "...",
            "parameters": {
                "type": "object",
                "properties": {
                    "description": {"type": "string", "description": "..."}
                },
                "required": ["description"]
            }
        }
    }
]
```

This schema is passed to the API alongside the conversation (`tools=tools`) so the model knows the tool exists, when to use it, and what argument to send. The `description` fields here are instructions **aimed at the model** — separate from the system prompt, because tool selection and argument construction are distinct decisions the model makes using this schema specifically, not the system prompt text.

### `app.py` — orchestration and interface

**`review_description(user_input)`** — the core tool-calling loop, run once per material description:

1. Sends the system prompt and the description to the model, along with the available `tools`.
2. If the model's response includes `tool_calls`, the model wants data before it can answer. For each tool call:
   - The arguments (sent as a JSON string) are parsed into a Python dict.
   - `find_potential_duplicates` is actually executed with those arguments.
   - The result is added back into the conversation as a `"role": "tool"` message, linked to the original call via `tool_call_id`.
3. Once every tool result is in the conversation, the model is called a **second time** so it can read the results and produce its real, final answer.
4. The final response — plain JSON text, per the system prompt — is parsed into a Python dict and returned.

This means a single description can cost up to three API calls: one to decide whether a tool is needed, one embeddings call inside the tool, and one to generate the final structured response.

**`process_csv(input_csv_path)`** — runs `review_description` once per row of the uploaded CSV, flattens each result (issues and duplicates, both lists, get joined into single readable strings since spreadsheets can't hold nested data), and returns everything as one results DataFrame.

**`save_results_to_csv(results_df, output_path)`** — writes that DataFrame to a `.csv` file.

**`handle_upload(uploaded_file)`** — the Gradio callback: takes the uploaded file, runs it through `process_csv` and `save_results_to_csv`, and returns the output path for Gradio to offer as a download.

**`demo`** — the Gradio `Interface` itself: a file upload in, a file download out.

## How a tool call actually flows

```
User uploads CSV
    ↓
process_csv() loops through each row
    ↓
review_description() — model call #1
    ↓ (model requests find_potential_duplicates)
find_potential_duplicates() — embeds description, compares to REFERENCE_DATA
    ↓ (result fed back into the conversation)
review_description() — model call #2, reads the tool result, returns final JSON
    ↓
process_csv() flattens the result into a row
    ↓
save_results_to_csv() writes the full results CSV
```

The reference data and its embeddings are the only thing *not* recomputed on every call — they're loaded once at startup in `context.py` and reused for every duplicate check in the batch.

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file:
```
OPENAI_API_KEY=sk-proj-your-key-here
```

Run it:
```bash
python app.py
```

This launches a local Gradio interface. Upload a CSV with a `material_description` column and download the reviewed results.

## Known limitations

- **No error handling on malformed model output** — if the model ever returns JSON that doesn't match the expected shape, `process_csv` will raise an exception partway through a batch rather than skipping that row.
- **Synchronous, one row at a time** — fine for small test files, slow for large batches, since each row costs 2-3 sequential API calls.
- **Similarity threshold (`0.7`) is a starting point**, not a tuned value — worth adjusting based on real score distributions from your own data.
- **Naming convention is a placeholder** — swap `[Product Name] [Descriptor] [Key Specs]` in the system prompt for your actual naming standard if you have one.
