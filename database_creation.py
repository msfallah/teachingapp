import os
import re
import json
import PyPDF2
from docx import Document
from pptx import Presentation

# For better equation extraction
try:
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    MARKER_AVAILABLE = True
except ImportError:
    MARKER_AVAILABLE = False
    print("Warning: marker-pdf not installed. Equations will not be properly formatted.")
    print("Install with: pip install marker-pdf")


def remove_noise(text, is_code=False, is_presentation=False):
    """Clean extracted text while preserving code formatting where needed."""
    if is_code:
        return text

    cleaned_lines = []
    for line in text.splitlines():
        line = re.sub(r'[\x00-\x1F\x7F-\x9F]+', '', line)

        if "xbel(" in line or "xp(z|x)" in line:
            continue

        if re.match(r'^\s*\d+\s*$', line):
            continue
        if re.match(r'^\s*Page\s+\d+', line, re.IGNORECASE):
            continue
        if re.search(r'table of contents', line, re.IGNORECASE):
            continue
        if re.search(r'^\s*CONTENTS\s*$', line, re.IGNORECASE):
            continue

        line = line.strip()

        if is_presentation:
            if len(line) == 0:
                continue
        else:
            if len(line) < 3:
                continue

            alpha_count = sum(ch.isalnum() for ch in line)
            if len(line) > 0 and (alpha_count / len(line)) < 0.3:
                continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file."""
    if MARKER_AVAILABLE:
        try:
            model_dict = create_model_dict()
            converter = PdfConverter(artifact_dict=model_dict)
            rendered = converter(pdf_path)
            return rendered.markdown.strip()
        except Exception as e:
            print(f"Marker extraction failed for {pdf_path}, falling back to PyPDF2: {e}")

    text = ""
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + '\n'
    return remove_noise(text)


def extract_text_from_docx(docx_path):
    """Extract text from a Word file."""
    text = ""
    document = Document(docx_path)
    for paragraph in document.paragraphs:
        text += paragraph.text + '\n'
    return remove_noise(text)


def extract_text_from_pptx(pptx_path):
    """Extract text from a PowerPoint file."""
    text = ""
    presentation = Presentation(pptx_path)

    for slide_num, slide in enumerate(presentation.slides, 1):
        text += f"\n=== Slide {slide_num} ===\n"

        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    para_text = paragraph.text.strip()
                    if para_text:
                        text += para_text + '\n'

            if shape.shape_type == 19:  # TABLE
                try:
                    table = shape.table
                    for row in table.rows:
                        row_text = " | ".join(
                            cell.text.strip() for cell in row.cells if cell.text.strip()
                        )
                        if row_text:
                            text += row_text + '\n'
                except Exception:
                    pass

    return remove_noise(text, is_presentation=True)


def extract_text_from_py(py_path):
    """Extract text from a Python file without code-cleaning."""
    with open(py_path, 'r', encoding='utf-8', errors='ignore') as file:
        text = file.read()
    return remove_noise(text, is_code=True)


def extract_text_from_txt(txt_path):
    """Extract text from a plain text file."""
    with open(txt_path, 'r', encoding='utf-8', errors='ignore') as file:
        text = file.read()
    return remove_noise(text)


def extract_text_from_ipynb(ipynb_path):
    """Extract clean text from a Jupyter notebook."""
    with open(ipynb_path, 'r', encoding='utf-8') as file:
        notebook = json.load(file)

    parts = []

    for i, cell in enumerate(notebook.get("cells", []), 1):
        cell_type = cell.get("cell_type", "")
        source = "".join(cell.get("source", [])).strip()

        if not source:
            continue

        if cell_type == "markdown":
            parts.append(f"\n=== Markdown Cell {i} ===\n{source}\n")
        elif cell_type == "code":
            parts.append(f"\n=== Code Cell {i} ===\n{source}\n")

            outputs = cell.get("outputs", [])
            output_texts = []

            for output in outputs:
                if "text" in output:
                    output_texts.append("".join(output["text"]))
                elif "data" in output and "text/plain" in output["data"]:
                    data = output["data"]["text/plain"]
                    if isinstance(data, list):
                        output_texts.append("".join(data))
                    else:
                        output_texts.append(str(data))

            if output_texts:
                parts.append(f"\n--- Output {i} ---\n" + "\n".join(output_texts) + "\n")

    return "\n".join(parts).strip()


def save_text_with_metadata(output_path, text, metadata):
    """Save cleaned text plus metadata into a text file."""
    with open(output_path, 'w', encoding='utf-8') as file:
        file.write("=== Metadata ===\n")
        file.write(json.dumps(metadata, indent=4))
        file.write("\n\n=== Content ===\n")
        file.write(text)


def process_single_file(file_path, output_dir):
    """
    Process one supported source file and write/update its processed text file.
    Returns the output path, or None if unsupported.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    file_name = os.path.basename(file_path)
    output_path = os.path.join(output_dir, f"{file_name}.txt")

    doc_type = None
    text = ""

    if file_name.lower().endswith('.pdf'):
        text = extract_text_from_pdf(file_path)
        doc_type = 'PDF'
    elif file_name.lower().endswith('.docx'):
        text = extract_text_from_docx(file_path)
        doc_type = 'Word Document'
    elif file_name.lower().endswith('.pptx'):
        text = extract_text_from_pptx(file_path)
        doc_type = 'PowerPoint Presentation'
    elif file_name.lower().endswith('.py'):
        text = extract_text_from_py(file_path)
        doc_type = 'Python Script'
    elif file_name.lower().endswith('.txt'):
        text = extract_text_from_txt(file_path)
        doc_type = 'Text File'
    elif file_name.lower().endswith('.ipynb'):
        text = extract_text_from_ipynb(file_path)
        doc_type = 'Jupyter Notebook'
    else:
        print(f"Skipping unsupported file format: {file_name}")
        return None

    metadata = {
        "file_name": file_name,
        "document_type": doc_type,
        "status": "Processed"
    }

    save_text_with_metadata(output_path, text, metadata)
    print(f"Finished processing: {file_name}")
    return output_path


def remove_processed_files_for_sources(source_filenames, output_dir):
    """
    Remove processed text files corresponding to removed source files.
    Example: lecture1.pdf -> lecture1.pdf.txt
    """
    removed = []

    for file_name in source_filenames:
        target = os.path.join(output_dir, f"{file_name}.txt")
        if os.path.exists(target):
            os.remove(target)
            removed.append(f"{file_name}.txt")
            print(f"Removed processed file: {file_name}.txt")

    return removed


def process_selected_files(input_dir, output_dir, selected_filenames):
    """
    Process only the specified source files from input_dir.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    processed = []
    skipped = []

    for file_name in selected_filenames:
        file_path = os.path.join(input_dir, file_name)

        if not os.path.isfile(file_path):
            skipped.append(file_name)
            continue

        result = process_single_file(file_path, output_dir)
        if result is None:
            skipped.append(file_name)
        else:
            processed.append(os.path.basename(result))

    return processed, skipped


def process_files(input_dir, output_dir):
    """Process all supported files in input_dir and save them in output_dir."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    processed = []
    skipped = []

    for file_name in os.listdir(input_dir):
        file_path = os.path.join(input_dir, file_name)

        if not os.path.isfile(file_path):
            continue

        result = process_single_file(file_path, output_dir)
        if result is None:
            skipped.append(file_name)
        else:
            processed.append(os.path.basename(result))

    return processed, skipped


if __name__ == "__main__":
    current_dir = os.path.dirname(__file__)
    input_directory = os.path.join(current_dir, "resources")
    output_directory = os.path.join(current_dir, "saved_data", "database")
    process_files(input_directory, output_directory)