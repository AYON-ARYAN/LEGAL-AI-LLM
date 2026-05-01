from flask import Flask, render_template, request, stream_with_context, Response, jsonify
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import os
import tempfile
import fitz 
from collections import defaultdict

from index_loader import retriever
from llm_client import run_llm_query
from embed_and_index import chunk_text_hybrid, embedder

from chromadb import Client
from chromadb.config import Settings

load_dotenv()
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()

def is_legal_query(query_text, document_texts=[]):
    """
    Uses the LLM as a classifier to determine if the query is legal-related.
    """
    context_snippet = query_text
    if document_texts:
        context_snippet += "\n\n" + document_texts[0][:500] 

    classifier_prompt = f"""
    Analyze the following text. Is it related to legal matters, proceedings, or documents?
    Respond with only the single word 'LEGAL' or 'NON-LEGAL'.

    Text to analyze:
    ---
    {context_snippet}
    ---
    """
    
    try:
        response_tokens = list(run_llm_query(classifier_prompt))
        classification = "".join(response_tokens).strip().upper()
        print(f"Guard Classification: {classification}") 
        return "LEGAL" in classification
    except Exception as e:
        print(f"Error during guard classification: {e}")
        return True 


def build_prompt(user_query, chunks):
    """Builds a basic prompt for non-document queries."""
    context = "\n".join(f"{i+1}. {getattr(chunk, 'text', str(chunk))}" for i, chunk in enumerate(chunks))
    return f"""You are a legal assistant. Use the following context to answer the question. \
Use Markdown for formatting, such as bolding key terms (**text**).\
Ensure the answer is well-structured and readable by using paragraphs or line breaks.

Context:
{context}

Question: {user_query}
Answer:"""

def extract_text_from_file(file_path, extension):
    if extension == ".pdf":
        doc = fitz.open(file_path)
        return "\n".join([page.get_text() for page in doc])
    elif extension == ".docx":
        from docx import Document
        doc = Document(file_path)
        return "\n".join([p.text for p in doc.paragraphs])
    elif extension == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        return ""


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/query", methods=["POST"])
def query():
    """Handles general queries without document uploads."""
    user_query = request.form["query"].strip()

   
    if not is_legal_query(user_query):
        return jsonify({
            'error': "I am a legal assistant and can only process queries related to legal matters.",
            'is_guard_error': True
        }), 422

    nodes = retriever.retrieve(user_query)
    prompt = build_prompt(user_query, nodes)
    def generate():
        for token in run_llm_query(prompt):
            yield token
    return Response(stream_with_context(generate()), mimetype="text/plain")


@app.route("/upload_and_query", methods=["POST"])
def upload_and_query():
    """Handles queries with one or more document uploads."""
    files = request.files.getlist("document")
    user_query = request.form.get("query", "").strip()

    if not files or all(f.filename == "" for f in files):
        return "No files selected.", 400
    if not user_query:
        return "No query provided.", 400

    document_texts = []
    all_chunks = []
    all_metadatas = []
    
    for file in files:
        if not file or file.filename == "": continue
        filename = secure_filename(file.filename)
        _, ext = os.path.splitext(filename)
        ext = ext.lower()
        if ext not in [".pdf", ".docx", ".txt"]:
            print(f"Skipping unsupported file type: {filename}")
            continue
        
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)
        text = extract_text_from_file(save_path, ext)

        if text.strip():
            document_texts.append(text) 
            chunks = chunk_text_hybrid(text)
            for chunk in chunks:
                all_chunks.append(chunk)
                all_metadatas.append({'source_document': filename})

    # GUARD CHECK
    if not is_legal_query(user_query, document_texts):
        return jsonify({
            'error': "I am a legal assistant and can only process documents and queries related to legal matters.",
            'is_guard_error': True
        }), 422

    if not all_chunks:
        return "Failed to extract any text from the provided files.", 400

    temp_client = Client(Settings(anonymized_telemetry=False))
    collection_name = "temp_upload_combined"
    try:
        temp_client.delete_collection(collection_name)
    except Exception:
        pass
    temp_collection = temp_client.create_collection(name=collection_name)

    documents_to_embed = [getattr(chunk, 'text', str(chunk)) for chunk in all_chunks]
    embeddings = embedder.encode(documents_to_embed, convert_to_numpy=True)
    ids = [f"combined_chunk_{i}" for i in range(len(documents_to_embed))]
    temp_collection.add(documents=documents_to_embed, embeddings=embeddings, ids=ids, metadatas=all_metadatas)

    query_embedding = embedder.encode([user_query])[0]
    results = temp_collection.query(
        query_embeddings=[query_embedding],
        n_results=15,
        include=['metadatas', 'documents']
    )
    
    top_chunks_texts = results["documents"][0]
    top_chunks_metadatas = results["metadatas"][0]
    
    grouped_chunks = defaultdict(list)
    for text, meta in zip(top_chunks_texts, top_chunks_metadatas):
        source = meta.get('source_document', 'Unknown Source')
        grouped_chunks[source].append(text)

    context_parts = []
    for source, chunks in grouped_chunks.items():
        context_parts.append(f"--- CONTEXT FROM: {source} ---")
        context_parts.extend(chunks)
    structured_context = "\n\n".join(context_parts)
    
    prompt = f"""You are a legal assistant. Your task is to answer the user's question based on context from one or more source documents.
The context is provided below, with each document's content clearly separated.
Your answer MUST be structured in the same way. For each source document that contains relevant information, create a heading using its filename (e.g., ### From document_name.pdf) and then provide the answer based ONLY on the context from that specific document.
If multiple documents are relevant, create a separate section for each. If a document's context is not relevant, do not mention it. Use Markdown for formatting.

---
CONTEXT:
{structured_context}
---

Question: {user_query}
Answer:"""

    def generate():
        for token in run_llm_query(prompt):
            yield token
    return Response(stream_with_context(generate()), mimetype="text/plain")

if __name__ == '__main__':
    app.run(debug=True, port=5002, use_reloader=False)