from FlagEmbedding import FlagReranker

reranker = None

def get_reranker():
  global reranker
  if reranker is None:
    reranker = FlagReranker('BAAI/bge-reranker-v2-m3')
  return reranker

def rerank(docs: list[str], query: str, k: int = 3) -> list[str]:

  # m3 rerank
  pairs = [(query, doc) for doc in docs]
  if not pairs:
    return []

  scores = get_reranker().compute_score(pairs)

  # rerank
  ranked = sorted(zip(scores, docs), reverse=True)
  top_docs = [doc for _, doc in ranked[:k]]

  return top_docs