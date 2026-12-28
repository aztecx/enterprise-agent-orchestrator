"""SQLite persistence for the synthetic ApexCloud workspace."""
import json
import sqlite3
from pathlib import Path

DB_PATH=Path(__file__).resolve().parent.parent/'apexcloud.sqlite3'
SEED_PATH=Path(__file__).resolve().parent.parent/'data'/'seed_data.json'

def connect():
    c=sqlite3.connect(DB_PATH); c.row_factory=sqlite3.Row; c.execute('PRAGMA foreign_keys=ON'); return c

def init_db():
    c=connect(); c.executescript("""
    CREATE TABLE IF NOT EXISTS records(id TEXT PRIMARY KEY, domain TEXT NOT NULL, resource TEXT NOT NULL, name TEXT NOT NULL, data TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, action TEXT, tool TEXT, record_id TEXT, payload TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE INDEX IF NOT EXISTS idx_records_domain_resource ON records(domain,resource);
    """); c.commit(); c.close()

def reset():
    c=connect(); c.execute('DROP TABLE IF EXISTS audit'); c.execute('DROP TABLE IF EXISTS records'); c.commit(); c.close(); init_db()
    seed=json.loads(SEED_PATH.read_text())
    c=connect();
    for r in seed['records']:
        c.execute('INSERT INTO records(id,domain,resource,name,data) VALUES(?,?,?,?,?)',(r['id'],r['domain'],r['resource'],r.get('name',r['id']),json.dumps(r)))
    c.commit(); c.close()

def all_records(domain=None,resource=None):
    c=connect(); q='SELECT * FROM records WHERE 1=1'; p=[]
    if domain: q+=' AND domain=?'; p.append(domain)
    if resource: q+=' AND resource=?'; p.append(resource)
    rows=[json.loads(x['data']) for x in c.execute(q,p)]; c.close(); return rows

def get_record(record_id):
    c=connect(); row=c.execute('SELECT * FROM records WHERE id=?',(record_id,)).fetchone(); c.close()
    return json.loads(row['data']) if row else None

def write_record(record, action, tool):
    c=connect(); record['updated_at']='now'; c.execute('INSERT OR REPLACE INTO records(id,domain,resource,name,data,updated_at) VALUES(?,?,?,?,?,CURRENT_TIMESTAMP)',(record['id'],record['domain'],record['resource'],record.get('name',record['id']),json.dumps(record))); c.execute('INSERT INTO audit(action,tool,record_id,payload) VALUES(?,?,?,?)',(action,tool,record['id'],json.dumps(record))); c.commit(); c.close(); return record

def delete_record(record_id, tool):
    c=connect(); cur=c.execute('DELETE FROM records WHERE id=?',(record_id,)); c.execute('INSERT INTO audit(action,tool,record_id,payload) VALUES(?,?,?,?)',('delete',tool,record_id,'{}')); c.commit(); c.close(); return cur.rowcount
