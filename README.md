# Customer Support + Order Chatbot

Reference implementation for the GenAI practical exam brief.

## Stack
- Flask + SQLite
- OpenAI API for FAQ answers
- TF-IDF retrieval over uploaded TXT/MD/PDF documents (simple local RAG)
- HTML/CSS/JavaScript frontend

## Run
1. Install Python 3.11+.
2. Create a virtual environment:
   `python -m venv .venv`
3. Activate it:
   Windows: `.venv\\Scripts\\activate`
   Linux/macOS: `source .venv/bin/activate`
4. `pip install -r requirements.txt`
5. Copy `.env.example` to `.env` and add your API key.
6. `python app.py`
7. Open http://127.0.0.1:5000

Admin credentials are controlled by `.env`.

## Demo flow
1. Register a user and log in.
2. Create a chat.
3. Ask an FAQ from an uploaded document.
4. Send an order request such as `order 2 burgers`.
5. Ask `track my order`.
6. Ask `cancel my order`.
7. Log in as admin, upload/delete knowledge-base files.
8. Show token/cost dashboard and user analytics.

## Architecture
Browser -> Flask routes -> intent classifier -> either order service or RAG -> LLM -> SQLite.
Uploaded documents are extracted, chunked at retrieval time, and searched with TF-IDF. Deleting a document removes its database record and uploaded file.

## Important
This is a learning/reference project. Before production use, replace plaintext passwords with password hashing, add CSRF protection, validate uploads more strictly, and use a proper vector database/embedding model if required by your instructor.
"# genai-customer-support-chatbot" 
