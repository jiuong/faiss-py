import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


model = SentenceTransformer('BAAI/bge-small-zh')

def get_small_model():
  return model

def embedding(texts: list[str]):
  vectors = model.encode(texts)
  vectors = np.array(vectors)
  # scaler
  faiss.normalize_L2(vectors)

  return vectors
