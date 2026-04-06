from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

from units import ensuer_2d

app = FastAPI()

# 加载模型
model = SentenceTransformer('BAAI/bge-small-zh')

# 初始化 FAISS
dim = 1024
index = faiss.IndexFlatL2(dim)

# save original text
documents = []

@app.post('/add')
def add_texts(texts: list[str]):
  global documents

  vectors = ensuer_2d(model.encode(texts))
  index.add(np.array(vectors))

  documents.extend(texts)
  return { "status": "ok", "count": len(documents) }


@app.post('/search')
def search(query: str, k: int = 3):
  q_vec = ensuer_2d(model.encode([query]))
  D, I = index.search(q_vec, k)

  results = [documents[i] for i in I[0]]
  return { "results": results }
