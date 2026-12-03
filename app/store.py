"""SQLite business store. Tool effects and idempotency keys commit atomically."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def uid(prefix):
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "business.sqlite3"
        with self.connect() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS sessions (
              id TEXT PRIMARY KEY, title TEXT, customer_id TEXT NOT NULL, device_id TEXT,
              created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS runs (
              id TEXT PRIMARY KEY, session_id TEXT NOT NULL, request_id TEXT NOT NULL,
              message TEXT NOT NULL, status TEXT NOT NULL, retrieval_mode TEXT NOT NULL,
              fault TEXT NOT NULL, answer TEXT DEFAULT '', citations TEXT DEFAULT '[]',
              interrupt TEXT DEFAULT 'null', ticket TEXT DEFAULT 'null', error TEXT DEFAULT '',
              created_at TEXT NOT NULL, started_at TEXT, completed_at TEXT,
              latency_ms REAL DEFAULT 0, UNIQUE(session_id,request_id));
            CREATE TABLE IF NOT EXISTS messages (
              id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
              run_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
              citations TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,
              UNIQUE(run_id,role));
            CREATE TABLE IF NOT EXISTS events (
              id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
              type TEXT NOT NULL, node TEXT NOT NULL, data TEXT NOT NULL,
              created_at TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS events_run ON events(run_id,id);
            CREATE TABLE IF NOT EXISTS tickets (
              id TEXT PRIMARY KEY, run_id TEXT NOT NULL UNIQUE, session_id TEXT NOT NULL,
              customer_id TEXT NOT NULL, device_id TEXT, summary TEXT NOT NULL,
              status TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS fault_uses (
              run_id TEXT NOT NULL, name TEXT NOT NULL, uses INTEGER NOT NULL DEFAULT 0,
              PRIMARY KEY(run_id,name));
            CREATE TABLE IF NOT EXISTS knowledge (id TEXT PRIMARY KEY, body TEXT NOT NULL);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def session(self, session_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            return dict(row) if row else None

    def sessions(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM sessions ORDER BY created_at DESC")]

    def create_session(self, customer_id, device_id):
        value = {"id": uid("SES"), "title": "新的服务会话", "customer_id": customer_id,
                 "device_id": device_id, "created_at": now()}
        with self.connect() as db:
            db.execute("INSERT INTO sessions VALUES (:id,:title,:customer_id,:device_id,:created_at)", value)
        return value

    def set_device(self, session_id, device_id):
        with self.connect() as db:
            db.execute("UPDATE sessions SET device_id=? WHERE id=?", (device_id,session_id))

    @staticmethod
    def decode_run(row):
        if not row:
            return None
        result = dict(row)
        for key in ("citations", "interrupt", "ticket"):
            result[key] = json.loads(result[key])
        return result

    def run(self, run_id):
        with self.connect() as db:
            return self.decode_run(db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone())

    def runs(self, session_id=None):
        with self.connect() as db:
            if session_id:
                rows = db.execute("SELECT * FROM runs WHERE session_id=? ORDER BY created_at", (session_id,))
            else:
                rows = db.execute("SELECT * FROM runs ORDER BY created_at")
            return [self.decode_run(row) for row in rows]

    def create_run(self, session_id, request_id, message, retrieval_mode, fault):
        """Serialize submission, enforcing one active turn per session."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT * FROM runs WHERE session_id=? AND request_id=?", (session_id,request_id)).fetchone()
            if previous:
                if previous["message"] != message or previous["retrieval_mode"] != retrieval_mode or previous["fault"] != fault:
                    raise ValueError("相同 request_id 的请求内容必须一致")
                return self.decode_run(previous), False
            busy = db.execute("SELECT id FROM runs WHERE session_id=? AND status IN ('queued','running','waiting_human','interrupted','failed')", (session_id,)).fetchone()
            if busy:
                raise ValueError(f"请先处理当前任务 {busy['id']}，再发送下一条消息")
            value = {"id": uid("RUN"), "session_id": session_id, "request_id": request_id,
                     "message": message, "status": "queued", "retrieval_mode": retrieval_mode,
                     "fault": fault, "created_at": now()}
            db.execute("INSERT INTO runs(id,session_id,request_id,message,status,retrieval_mode,fault,created_at) VALUES (:id,:session_id,:request_id,:message,:status,:retrieval_mode,:fault,:created_at)", value)
            db.execute("INSERT INTO messages(session_id,run_id,role,content,created_at) VALUES (?,?,?,?,?)", (session_id,value["id"],"user",message,value["created_at"]))
            db.execute("UPDATE sessions SET title=CASE WHEN title='新的服务会话' THEN ? ELSE title END WHERE id=?", (message[:26],session_id))
        return self.run(value["id"]), True

    def update_run(self, run_id, **changes):
        allowed = {"status","answer","citations","interrupt","ticket","error","started_at","completed_at","latency_ms","fault"}
        if not changes or not set(changes) <= allowed:
            raise ValueError("Invalid run update")
        cooked = {k: dumps(v) if k in {"citations","interrupt","ticket"} else v for k,v in changes.items()}
        with self.connect() as db:
            assignments = ",".join(f"{key}=?" for key in cooked)
            db.execute(f"UPDATE runs SET {assignments} WHERE id=?", (*cooked.values(), run_id))

    def save_answer(self, run_id, text, citations):
        run = self.run(run_id)
        with self.connect() as db:
            db.execute("INSERT INTO messages(session_id,run_id,role,content,citations,created_at) VALUES (?,?,?,?,?,?) ON CONFLICT(run_id,role) DO UPDATE SET content=excluded.content,citations=excluded.citations", (run["session_id"],run_id,"assistant",text,dumps(citations),now()))

    def messages(self, session_id):
        with self.connect() as db:
            values = [dict(r) for r in db.execute("SELECT * FROM messages WHERE session_id=? ORDER BY id", (session_id,))]
        for value in values:
            value["citations"] = json.loads(value["citations"])
        return values

    def event(self, run_id, event_type, node, data):
        value = {"run_id":run_id,"type":event_type,"node":node,"data":data,"created_at":now()}
        with self.connect() as db:
            cur = db.execute("INSERT INTO events(run_id,type,node,data,created_at) VALUES (?,?,?,?,?)", (run_id,event_type,node,dumps(data),value["created_at"]))
            value["id"] = cur.lastrowid
        return value

    def events(self, run_id, after=0):
        with self.connect() as db:
            values = [dict(r) for r in db.execute("SELECT * FROM events WHERE run_id=? AND id>? ORDER BY id", (run_id,after))]
        for value in values:
            value["data"] = json.loads(value["data"])
        return values

    def consume_fault(self, run_id, name):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT uses FROM fault_uses WHERE run_id=? AND name=?", (run_id,name)).fetchone()
            uses = row["uses"] if row else 0
            db.execute("INSERT INTO fault_uses VALUES (?,?,1) ON CONFLICT(run_id,name) DO UPDATE SET uses=uses+1", (run_id,name))
            return uses == 0

    def fault_used(self, run_id, name):
        with self.connect() as db:
            row = db.execute("SELECT uses FROM fault_uses WHERE run_id=? AND name=?",(run_id,name)).fetchone()
            return bool(row and row["uses"])

    def create_ticket(self, run_id, device_id, summary, note=""):
        run = self.run(run_id)
        session = self.session(run["session_id"])
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT * FROM tickets WHERE run_id=?", (run_id,)).fetchone()
            if existing:
                return dict(existing), False
            stamp = now()
            value = {"id":uid("TKT"),"run_id":run_id,"session_id":session["id"],
                     "customer_id":session["customer_id"],"device_id":device_id,
                     "summary":summary[:500],"status":"open","note":note[:1000],
                     "created_at":stamp,"updated_at":stamp}
            db.execute("INSERT INTO tickets VALUES (:id,:run_id,:session_id,:customer_id,:device_id,:summary,:status,:note,:created_at,:updated_at)", value)
        return value, True

    def tickets(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM tickets ORDER BY created_at DESC")]

    def update_ticket(self, ticket_id, status, note):
        with self.connect() as db:
            db.execute("UPDATE tickets SET status=?,note=?,updated_at=? WHERE id=?", (status,note,now(),ticket_id))
            row = db.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
        return dict(row) if row else None

    def seed_knowledge(self, documents):
        with self.connect() as db:
            for doc in documents:
                db.execute("INSERT OR IGNORE INTO knowledge VALUES (?,?)", (doc["id"],dumps(doc)))

    def knowledge(self):
        with self.connect() as db:
            return [json.loads(r["body"]) for r in db.execute("SELECT * FROM knowledge ORDER BY id")]

    def put_knowledge(self, doc):
        with self.connect() as db:
            db.execute("INSERT INTO knowledge VALUES (?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body", (doc["id"],dumps(doc)))
        return doc
