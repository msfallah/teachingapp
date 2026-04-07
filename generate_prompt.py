"""
generate_prompt.py

Reads the course materials and auto-generates system_prompt.txt and rag_prompt.txt
in the prompts/ directory using the Azure OpenAI API.

Usage:
    python generate_prompt.py [--resources-dir resources_i] [--module-name "Intelligent Vehicle Design"]
"""

import os
import argparse
from openai import AzureOpenAI
import streamlit as st


PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts", "module")
GENERAL_DIR = os.path.join(os.path.dirname(__file__), "prompts", "general")


def collect_document_titles(resources_dir: str) -> list[str]:
    """Return a sorted list of PDF/document filenames from the given directory."""
    titles = []
    if not os.path.isdir(resources_dir):
        print(f"Warning: resources directory not found: {resources_dir}")
        return titles
    for fname in sorted(os.listdir(resources_dir)):
        ext = os.path.splitext(fname)[1].lower()
        if ext in (".pdf", ".docx", ".pptx", ".txt"):
            # Strip extension for a cleaner title
            titles.append(os.path.splitext(fname)[0])
    return titles


def load_equation_formatting() -> str:
    """Load the canonical equation/code formatting rules from prompts/general/."""
    path = os.path.join(GENERAL_DIR, "equation_formatting.txt")
    if os.path.isfile(path):
        with open(path, "r") as f:
            return f.read()
    return ""


def build_generation_prompt(module_name: str, document_titles: list[str]) -> str:
    titles_block = "\n".join(f"- {t}" for t in document_titles) if document_titles else "(no documents found)"
    formatting_rules = load_equation_formatting()
    formatting_section = (
        f"\nUse EXACTLY the following formatting rules verbatim in both prompts:\n\n{formatting_rules}\n"
        if formatting_rules else
        "- Includes CRITICAL formatting rules for LaTeX math (block equations with $$...$$, inline with $...$, never parentheses around equations, labels outside math mode, use \\text{{}} for words inside equations)\n"
        "- Includes CRITICAL formatting rules for code (markdown code blocks with language specifier)"
    )
    return f"""You are helping configure a RAG-based teaching assistant chatbot for university students.

The module is called: **{module_name}**

The following documents are available in the knowledge base:
{titles_block}

Your task is to generate TWO prompts for this assistant:

---

## PROMPT 1: SYSTEM PROMPT
A system prompt that:
- Introduces the assistant as a virtual teaching assistant for the **{module_name}** module
- Defines the scope of topics the assistant can answer (derived from the document titles above)
{formatting_section}
- Lists other academic guidelines (academic tone, no references section in response, encourage independent problem-solving, etc.)

## PROMPT 2: RAG PROMPT TEMPLATE
A RAG prompt template that:
- Has exactly two placeholders: `<QUERY>` and `<CONTEXT>` (these will be substituted at runtime)
- Starts with the sections `### QUERY:`, `<QUERY>`, `### CONTEXT:`, `<CONTEXT>`, then `### INSTRUCTIONS:`
- Contains numbered instructions covering: scope validation (with polite refusal for off-topic queries), citation/source usage, LaTeX formatting rules, code formatting rules, academic guidelines
- The scope section should list the specific topic areas from the {module_name} module derived from the document titles

---

Output ONLY the two prompts, separated by this exact delimiter on its own line:
===SYSTEM_PROMPT===
(system prompt content here)
===RAG_PROMPT===
(rag prompt template content here)
===END===

Do not include any other text outside these delimiters."""


def parse_generated_output(output: str) -> tuple[str, str]:
    """Parse the model output into (system_prompt, rag_prompt)."""
    try:
        system_start = output.index("===SYSTEM_PROMPT===") + len("===SYSTEM_PROMPT===")
        rag_start = output.index("===RAG_PROMPT===")
        rag_content_start = rag_start + len("===RAG_PROMPT===")
        end_marker = output.index("===END===")

        system_prompt = output[system_start:rag_start].strip()
        rag_prompt = output[rag_content_start:end_marker].strip()
        return system_prompt, rag_prompt
    except ValueError as e:
        raise ValueError(f"Could not parse generated output. Missing delimiter: {e}\n\nRaw output:\n{output[:500]}")


def main():
    parser = argparse.ArgumentParser(description="Generate prompts from course materials")
    parser.add_argument("--resources-dir", default="resources",
                        help="Path to resources directory (default: resources)")
    parser.add_argument("--module-name", default="Intelligent Vehicle Design",
                        help="Module name (default: 'Intelligent Vehicle Design')")
    parser.add_argument("--model", default="gpt-5.1",
                        help="Azure OpenAI model to use (default: gpt-5.1)")
    args = parser.parse_args()

    # Resolve resources dir relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    resources_dir = os.path.join(script_dir, args.resources_dir)

    # Collect document titles
    print(f"Scanning materials in: {resources_dir}")
    titles = collect_document_titles(resources_dir)
    print(f"Found {len(titles)} documents")

    # Build the generation prompt
    gen_prompt = build_generation_prompt(args.module_name, titles)

    # Connect to Azure OpenAI
    api_key = st.secrets["AZURE_OPENAI_API_KEY"]
    endpoint = st.secrets["AZURE_OPENAI_ENDPOINT"]

    if not api_key or not endpoint:
        raise EnvironmentError(
            "AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT must be set in the environment or .env file"
        )

    client = AzureOpenAI(
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version="2025-01-01-preview",
        default_headers={"api-key": api_key},
    )

    print(f"Calling {args.model} to generate prompts...")
    response = client.chat.completions.create(
        model=args.model,
        temperature=0.3,
        messages=[
            {
                "role": "system",
                "content": "You are an expert at writing prompts for RAG-based educational chatbots.",
            },
            {"role": "user", "content": gen_prompt},
        ],
    )
    output = response.choices[0].message.content

    # Parse the output
    system_prompt, rag_prompt = parse_generated_output(output)

    # Write to files
    os.makedirs(PROMPTS_DIR, exist_ok=True)
    system_path = os.path.join(PROMPTS_DIR, "system_prompt.txt")
    rag_path = os.path.join(PROMPTS_DIR, "rag_prompt.txt")
    module_name_path = os.path.join(PROMPTS_DIR, "module_name.txt")

    with open(system_path, "w") as f:
        f.write(system_prompt)
    with open(rag_path, "w") as f:
        f.write(rag_prompt)
    with open(module_name_path, "w") as f:
        f.write(args.module_name)

    print(f"Saved system prompt  → {system_path}")
    print(f"Saved RAG prompt     → {rag_path}")
    print(f"Saved module name    → {module_name_path}")
    print("Done. Restart the app to pick up the new prompts.")


if __name__ == "__main__":
    main()
