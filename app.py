from flask import Flask, request, render_template, redirect, url_for
import os
from werkzeug.utils import secure_filename
from rag_system import answer_question, create_vector_store, load_and_split_documents, init_db
from langchain_huggingface import HuggingFaceEmbeddings
import shutil  # For clearing folder

app = Flask(__name__)

# Config
UPLOAD_FOLDER = 'docs'
ALLOWED_EXTENSIONS = {'pdf', 'txt'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global vector store (reloaded after upload or clear)
vector_store = None
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def rebuild_index():
    global vector_store
    chunks = load_and_split_documents()
    if chunks:
        vector_store = create_vector_store(chunks)
        print("Index rebuilt with uploaded documents.")
    else:
        vector_store = None
        print("No documents yet — index is empty.")

# Clear all documents and rebuild index
def clear_documents():
    folder = app.config['UPLOAD_FOLDER']
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        if os.path.isfile(file_path):
            os.unlink(file_path)
    rebuild_index()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Initialize on startup (likely empty at first)
init_db()
rebuild_index()

@app.route("/", methods=["GET", "POST"])
def index():
    global vector_store
    message = None
    error = None
    answer = None
    question = None

    if request.method == "POST":
        # Upload file
        if 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                error = "No file selected"
            elif file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)
                message = f"File '{filename}' uploaded. Rebuilding index..."
                rebuild_index()
            else:
                error = "Invalid file type (only PDF and TXT allowed)"

        # Ask question
        elif 'question' in request.form:
            question = request.form['question'].strip()
            if not question:
                error = "Please enter a valid question."
            elif vector_store is None or not load_and_split_documents():
                error = "No documents uploaded yet. Please upload at least one PDF or TXT file first."
            else:
                try:
                    answer = answer_question(question, vector_store)
                except Exception as e:
                    error = f"Error generating answer: {str(e)}"
                    print(f"Error: {e}")

        # Clear documents
        elif 'clear' in request.form:
            clear_documents()
            message = "All documents cleared. Index reset to empty."

    return render_template("index.html", 
                          question=question, 
                          answer=answer, 
                          message=message, 
                          error=error)

if __name__ == "__main__":
    app.run(debug=True)