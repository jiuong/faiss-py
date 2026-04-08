from fastapi import FastAPI
from pydantic import BaseModel
from data.sqlite3_db import (
  add_texts as add_texts_to_sqlite3,
  select_texts as select_texts_from_sqlite3
)
from faiss_manager import faiss_manager
from model.rerank import rerank
from model.small import (
  embedding as embedding_to_small_model,
)
class EmbeddingRequest(BaseModel):
  texts: list[str]

class AddRequest(BaseModel):
  texts: list[str]
  userid: str

class EmbeddingResponse(BaseModel):
  results: list[list[float]]

class SearchRequest(BaseModel):
  query: str
  k: int = 3
  userid: str = ''

app = FastAPI()

@app.post('/embedding', response_model=EmbeddingResponse)
def embedding_api(req: EmbeddingRequest):
  texts = req.texts
  return { "results": embedding_to_small_model(texts).tolist() }

@app.post('/add')
def add_texts(req: AddRequest):
  texts = req.texts
  userid = req.userid
  # save original texts to sqlite3 DB
  ids = add_texts_to_sqlite3(texts, userid)
  vectors = embedding_to_small_model(texts)
  # add texts' vectors to faiss with sqlite DB ids
  ids = faiss_manager.add(vectors, ids)

  return { "status": "ok", "count": len(ids) }


@app.post('/search')
def search(req: SearchRequest):
  query = req.query
  k = req.k or 3
  userid = req.userid
  q_vec = embedding_to_small_model([query])
  _, I = faiss_manager.search(q_vec, 10)
  ids = I[0]
  results = select_texts_from_sqlite3(ids, userid)
  # rerank
  results = rerank(results, query, k)

  return { "results": results }
