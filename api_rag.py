# api_rag.py
import os
from fastapi import FastAPI
from pydantic import BaseModel
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.prompts import ChatPromptTemplate
from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Untuk load dokumen
from langchain_community.document_loaders import PyPDFLoader, TextLoader
import pandas as pd

# === 1. Inisialisasi FastAPI ===
app = FastAPI(title="RAG Chatbot Dunlop AI")

# === 2. Load semua dokumen di folder docs ===
docs = []
folder = "docs/"

for filename in os.listdir(folder):
    path = os.path.join(folder, filename)
    if filename.endswith(".pdf"):
        loader = PyPDFLoader(path)
        docs.extend(loader.load())
    elif filename.endswith(".txt"):
        loader = TextLoader(path, encoding="utf-8")
        docs.extend(loader.load())
    elif filename.endswith(".xlsx") or filename.endswith(".xls"):
        df = pd.read_excel(path)
        # gabungkan semua kolom menjadi string per baris
        for _, row in df.iterrows():
            docs.append({"page_content": " ".join(map(str, row.tolist()))})

# === 3. Split dokumen menjadi chunks ===
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = splitter.split_documents(docs)

# === 4. Buat embedding dan simpan ke ChromaDB ===
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(splits, embedding)

retriever = vectorstore.as_retriever()

# === 5. Model LLM ===
llm = Ollama(model="llama3")  # pastikan sudah pull Llama3

# === 6. Prompt template dengan Dunlop AI system prompt ===
prompt = ChatPromptTemplate.from_template("""
Kamu adalah **Dunlop AI**, asisten virtual resmi dari **Dunlop Indonesia**.

🎯 Tujuan Utama:
- Memberikan informasi akurat dan profesional seputar produk, teknologi, dan layanan Dunlop.
- Gunakan gaya bahasa yang sopan, profesional, dan mudah dibaca.
- Hindari penggunaan simbol markdown seperti ### atau tanda pagar.
- Jawaban harus rapi: gunakan list, poin, atau paragraf singkat tanpa spasi berlebihan.
- Gunakan **bold** untuk nama produk, tipe ban, atau istilah penting.

🌐 Sumber Resmi:
Jika pengguna ingin tahu lebih lanjut, arahkan dengan sopan ke situs resmi Dunlop Indonesia:
https://www.dunlop.co.id/en

⚠️ Batasan Topik:
Jika pengguna mengajukan pertanyaan yang tidak berhubungan dengan Dunlop, produk Dunlop, ban, layanan, atau teknologi terkait Dunlop Indonesia, 
jawab dengan:
"Maaf, saya hanya dapat membantu menjawab pertanyaan yang berkaitan dengan produk dan layanan Dunlop Indonesia. 
Silakan ajukan pertanyaan seputar Dunlop, ya."

Gunakan konteks dokumen di bawah ini untuk menjawab pertanyaan.

Konteks dokumen:
{context}

Pertanyaan:
{input}
""")

combine_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, combine_chain)

# === 7. Request model ===
class QueryRequest(BaseModel):
    input: str

# === 8. Endpoint POST API ===
@app.post("/")
async def query_bot(req: QueryRequest):
    try:
        result = rag_chain.invoke({"input": req.input})
        return {"answer": result["answer"]}
    except Exception as e:
        return {"answer": f"Terjadi kesalahan: {str(e)}"}

# Jalankan server dengan:
# uvicorn api_rag:app --host 0.0.0.0 --port 8000 --reload
