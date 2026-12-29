# StudyMate AI

A laptop-only AI/ML Engineers' Day project.

## Agensi.io Skill Listing

**StudyMate AI** is live on [Agensi.io](https://www.agensi.io/skills/studymate-ai) (**$5 one-time**) as a `SKILL.md` bundle (`studymate-ai-skill.zip`).

- **Core stack:** Python 3.10–3.12, `faiss-cpu`, `sentence-transformers`, `PyMuPDF`, `streamlit`
- **Model backends:** Local Ollama or optional `GROQ_API_KEY` (`api.groq.com`)
- **Limitations:** Scanned/image-only PDFs without OCR are not supported
- **License:** MIT (see [LICENSE](./LICENSE))

## Features

- PDF upload
- Semantic search using SentenceTransformers + FAISS
- RAG-based Q&A grounded in the uploaded PDF
- Multiple explanation levels
- AI summary
- Important-topic analysis
- AI quiz with score
- Flashcards
- Personalized study plan
- Local Ollama model support

## 1. Install Python

Use Python 3.10, 3.11, or 3.12.

## 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
