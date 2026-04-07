# TeachingApp

AI-powered personalised learning assistant for higher education.

## Overview

TeachingApp is a commercial product prototype designed to improve how students learn with AI and how educators understand student questions.

The current system combines:

- personalised responses informed by student profiles
- conversation memory for context-aware support
- question analytics and logging
- separate student and lecturer interfaces
- a modular codebase for future product development

## Current capabilities

- **Profile-informed responses**: adjusts explanations using structured student profile data
- **Context-aware conversations**: keeps recent interaction history to support continuity
- **Question analytics**: logs and classifies student questions for later review
- **Lecturer interface**: provides a separate interface for educator-facing workflows
- **Document and retrieval pipeline**: includes ingestion, prompt generation, and vector search components

## Project structure

```text
.
├── main.py
├── student_interface.py
├── lecturer_interface.py
├── response.py
├── contextualchathandler.py
├── student_profiles.py
├── question_analytics.py
├── generate_prompt.py
├── vectorisation.py
├── pipeline_helpers.py
├── database_creation.py
├── requirements.txt
└── README.md
```

## Local setup

### 1. Clone the repository

```bash
git clone https://github.com/msfallah/teachingapp.git
cd teachingapp
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file or export the variables you need for your environment. At minimum, the app expects access to OpenAI services.

Typical variables may include:

```bash
OPENAI_API_KEY=your_api_key_here
```

If you are using Streamlit secrets, configure them in `.streamlit/secrets.toml` instead.

## Running the app

Launch the application selector:

```bash
python main.py
```

You will then be prompted to choose:

- `1` for the student interface
- `2` for the lecturer interface

You can also run either interface directly with Streamlit:

```bash
streamlit run student_interface.py
```

or

```bash
streamlit run lecturer_interface.py
```

## Notes

- This repository is currently private and under active development.
- The codebase is an early-stage product prototype rather than a finished production system.
- Local data folders, generated databases, and secrets should be excluded from version control.

## Roadmap

Planned next steps include:

- stronger personalisation logic
- improved retrieval and response grounding
- lecturer analytics dashboards
- cleaner deployment workflow
- product-ready user experience and infrastructure

## Contact

Saber Fallah  
s.fallah@surrey.ac.uk
