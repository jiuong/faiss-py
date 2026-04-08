# faiss_manager.py
import os
import time
import threading
import numpy as np
import faiss

DIM = 512
INDEX_PATH = os.path.abspath("./faiss-index/faiss.index")

class FaissManager:
    def __init__(self):
        self.index = None
        self.lock = threading.Lock()
        self.last_save_time = time.time()
        self.save_interval = 10      # 秒
        self.save_threshold = 20     # 累计写入次数
        self.pending = 0
        self._load_or_init()

    # ========= 初始化 =========
    def _load_or_init(self):
        os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)

        if os.path.exists(INDEX_PATH):
            try:
                self.index = faiss.read_index(INDEX_PATH)
                print("✅ FAISS index loaded")
            except Exception:
                print("⚠️ index损坏，重建")
                self.index = self._create_index()
        else:
            self.index = self._create_index()

    def _create_index(self):
        base = faiss.IndexFlatIP(DIM)
        return faiss.IndexIDMap(base)


    # ========= 添加 =========
    def add(self, vectors: np.ndarray, ids: list[int]):
        with self.lock:
            self.index.add_with_ids(vectors, np.array(ids))
            self.pending += len(ids)

            if self._should_save():
                self._save()
        
        return ids

    # ========= 查询 =========
    def search(self, vectors: np.ndarray, k=5):
        with self.lock:
            scores, ids = self.index.search(vectors, k)
        return scores, ids

    # ========= 保存策略 =========
    def _should_save(self):
        return (
            self.pending >= self.save_threshold or
            time.time() - self.last_save_time > self.save_interval
        )

    def _save(self):
        tmp_path = INDEX_PATH + ".tmp"

        faiss.write_index(self.index, tmp_path)
        os.replace(tmp_path, INDEX_PATH)  # ⭐原子替换

        self.last_save_time = time.time()
        self.pending = 0

        print("💾 FAISS index saved")

    # ========= 手动保存 =========
    def force_save(self):
        with self.lock:
            self._save()


# ⭐全局单例
faiss_manager = FaissManager()