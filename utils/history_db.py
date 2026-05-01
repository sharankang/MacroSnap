import sqlite3
import os
import json

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "history.db")
IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "images")

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    os.makedirs(IMAGES_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time TEXT,
            kcal REAL,
            items TEXT
        )
    ''')
    try:
        c.execute('ALTER TABLE history ADD COLUMN image_path TEXT')
    except sqlite3.OperationalError:
        pass
    try:
        c.execute('ALTER TABLE history ADD COLUMN totals TEXT')
    except sqlite3.OperationalError:
        pass
    try:
        c.execute('ALTER TABLE history ADD COLUMN raw_items TEXT')
    except sqlite3.OperationalError:
        pass
        
    conn.commit()
    conn.close()

def add_history(time_str: str, kcal: float, item_names: list, image_path: str = None, totals: dict = None, raw_items: list = None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO history (time, kcal, items, image_path, totals, raw_items) 
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (
        time_str, 
        kcal, 
        json.dumps(item_names), 
        image_path, 
        json.dumps(totals) if totals else None,
        json.dumps(raw_items) if raw_items else None
    ))
    conn.commit()
    conn.close()

def get_history(limit=5):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    # Fetch latest items first
    c.execute('SELECT id, time, kcal, items, image_path, totals, raw_items FROM history ORDER BY id DESC LIMIT ?', (limit,))
    rows = c.fetchall()
    conn.close()
    
    history = []
    for row in rows:
        history.append({
            "id": row[0],
            "time": row[1],
            "kcal": row[2],
            "items": json.loads(row[3]) if row[3] else [],
            "image_path": row[4],
            "totals": json.loads(row[5]) if row[5] else None,
            "raw_items": json.loads(row[6]) if row[6] else None
        })
    return history

def clear_history():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('DELETE FROM history')
    conn.commit()
    conn.close()
    
    # Also delete saved images
    if os.path.exists(IMAGES_DIR):
        for f in os.listdir(IMAGES_DIR):
            os.remove(os.path.join(IMAGES_DIR, f))

init_db()
