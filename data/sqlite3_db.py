import sqlite3

DB_PATH = 'docs.db'

def get_conn():
  conn = sqlite3.connect(DB_PATH, check_same_thread=False)
  return conn

def init_db():
  conn = get_conn()
  cursor = conn.cursor()
  cursor.execute("""
                CREATE TABLE IF NOT EXISTS docs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT,
                userid TEXT
                )
                """)
  conn.commit()

init_db()


def add_texts(texts: list[str], userid: str):
  ids = []

  conn = get_conn()
  cursor = conn.cursor()
  for text in texts:
    cursor.execute('INSERT INTO docs (content, userid) VALUES (?, ?)', (text, userid))
    ids.append(cursor.lastrowid)
  
  conn.commit()

  return ids

def select_texts(ids: list[int], userid: str) -> list[str]:
  conn = get_conn()
  cursor = conn.cursor()
  results = []
  for i in ids:
    cursor.execute('SELECT content FROM docs WHERE id=? AND userid=?', (int(i),userid))
    row = cursor.fetchone()
    if row:
      results.append(row[0])

  return results

def select_all_texts() -> list[list[int], list[str]]:
  conn = get_conn()
  cursor = conn.cursor()
  cursor.execute('SELECT id, content, userid FROM docs')
  rows = cursor.fetchall()

  return rows

def delete_texts(ids: list[int], userid: str):
  conn = get_conn()
  cursor = conn.cursor()
  for id in ids:
    cursor.execute("DELETE FROM docs WHERE id=? AND userid=?", (int(id), userid))
    conn.commit()
