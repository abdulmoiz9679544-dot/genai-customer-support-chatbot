import os, sqlite3, uuid, math
from datetime import datetime
from pathlib import Path
from functools import wraps

from flask import Flask, request, jsonify, session, redirect, render_template, flash
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
BASE = Path(__file__).parent
DB = BASE / "data" / "app.db"
UPLOADS = BASE / "data" / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None

def db():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    con = db()
    con.executescript("""
    CREATE TABLE IF NOT EXISTS users(
      id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
      email TEXT UNIQUE NOT NULL, password TEXT NOT NULL,
      created_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS chats(
      id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
      title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS messages(
      id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL,
      role TEXT NOT NULL, content TEXT NOT NULL, intent TEXT,
      input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0,
      estimated_cost REAL DEFAULT 0, created_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS documents(
      id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL,
      path TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS orders(
      id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
      item TEXT NOT NULL, quantity INTEGER NOT NULL, status TEXT NOT NULL,
      created_at TEXT NOT NULL);
    """)
    con.commit()
    con.close()

def now(): return datetime.utcnow().isoformat(timespec="seconds")

def login_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        if "user_id" not in session: return redirect("/login")
        return fn(*a, **kw)
    return wrapper

def admin_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        if not session.get("admin"): return redirect("/admin/login")
        return fn(*a, **kw)
    return wrapper

def extract_text(path):
    ext = path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")

def chunks(text, size=900):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]

def retrieve(query, top_n=4):
    con = db()
    docs = con.execute("SELECT id, filename, content FROM documents").fetchall()
    con.close()
    all_chunks, meta = [], []
    for d in docs:
        for c in chunks(d["content"]):
            if c.strip():
                all_chunks.append(c)
                meta.append(d["filename"])
    if not all_chunks: return []
    vec = TfidfVectorizer(stop_words="english")
    X = vec.fit_transform(all_chunks)
    q = vec.transform([query])
    scores = cosine_similarity(q, X).ravel()
    idxs = scores.argsort()[-top_n:][::-1]
    return [(all_chunks[i], meta[i], float(scores[i])) for i in idxs if scores[i] > 0]

def classify(msg):
    s = msg.lower()
    if any(x in s for x in ["cancel order", "cancel my order", "cancellation"]): return "cancel"
    if any(x in s for x in ["track order", "where is my order", "order status", "tracking"]): return "track"
    if any(x in s for x in ["order", "buy", "purchase", "want", "need"]) and any(c.isdigit() for c in s):
        return "place_order"
    return "faq"

def estimate_cost(inp, out):
    # Example estimate only; update to your provider/model pricing.
    return (inp * 0.15 + out * 0.60) / 1_000_000

def llm_answer(user_msg, context):
    if not client:
        return "OPENAI_API_KEY is not configured. Add it to .env, then restart the app."
    prompt = f"""You are the customer support assistant for a small business.
Answer using the supplied knowledge-base context when the question is an FAQ.
If the context does not contain the answer, say you don't have that information.
Be concise and helpful.

KNOWLEDGE BASE:
{context or "No relevant knowledge-base content found."}

CUSTOMER:
{user_msg}
"""
    r = client.chat.completions.create(
        model=os.getenv("MODEL", "gpt-4o-mini"),
        messages=[{"role":"system","content":"You are a helpful support bot."},
                  {"role":"user","content":prompt}],
        temperature=0.2
    )
    text = r.choices[0].message.content or ""
    usage = r.usage
    return text, (usage.prompt_tokens or 0), (usage.completion_tokens or 0)

init_db()

@app.route("/")
def home():
    return redirect("/chat" if "user_id" in session else "/login")

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        name,email,password = request.form["name"],request.form["email"],request.form["password"]
        con=db()
        try:
            con.execute("INSERT INTO users(name,email,password,created_at) VALUES(?,?,?,?)",(name,email,password,now()))
            con.commit(); flash("Account created. Please login.")
            return redirect("/login")
        except sqlite3.IntegrityError:
            flash("Email already exists.")
        finally: con.close()
    return render_template("auth.html", title="Register", register=True)

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        con=db(); u=con.execute("SELECT * FROM users WHERE email=? AND password=?",(request.form["email"],request.form["password"])).fetchone(); con.close()
        if u:
            session["user_id"]=u["id"]; session["user_name"]=u["name"]; return redirect("/chat")
        flash("Invalid login.")
    return render_template("auth.html", title="Login", register=False)

@app.route("/logout")
def logout():
    session.clear(); return redirect("/login")

@app.route("/chat")
@login_required
def chat():
    con=db()
    chats=con.execute("SELECT * FROM chats WHERE user_id=? ORDER BY updated_at DESC",(session["user_id"],)).fetchall()
    con.close()
    return render_template("chat.html", chats=chats)

@app.route("/api/chats", methods=["POST"])
@login_required
def new_chat():
    con=db(); t=now()
    cur = con.execute(
        "INSERT INTO chats(user_id, title, created_at, updated_at) VALUES(?,?,?,?)",
        (session["user_id"], "New Chat", t, t)
    )
    con.commit(); cid=cur.lastrowid; con.close()
    return jsonify({"id":cid})

@app.route("/api/chats/<int:cid>")
@login_required
def get_chat(cid):
    con=db()
    c=con.execute("SELECT * FROM chats WHERE id=? AND user_id=?",(cid,session["user_id"])).fetchone()
    msgs=con.execute("SELECT * FROM messages WHERE chat_id=? ORDER BY id",(cid,)).fetchall()
    con.close()
    if not c: return jsonify({"error":"not found"}),404
    return jsonify({"chat":dict(c),"messages":[dict(m) for m in msgs]})

@app.route("/api/chat/<int:cid>", methods=["POST"])
@login_required
def send(cid):
    data=request.get_json(); msg=(data.get("message") or "").strip()
    if not msg: return jsonify({"error":"message required"}),400
    con=db()
    c=con.execute("SELECT * FROM chats WHERE id=? AND user_id=?",(cid,session["user_id"])).fetchone()
    if not c: con.close(); return jsonify({"error":"not found"}),404

    intent=classify(msg)
    reply=""; inp=out=0

    if intent=="place_order":
        item=msg
        import re
        nums=re.findall(r"\b\d+\b", msg)
        qty=int(nums[0]) if nums else 1
        cur=con.execute("INSERT INTO orders(user_id,item,quantity,status,created_at) VALUES(?,?,?,?,?)",
                        (session["user_id"],item,qty,"PLACED",now()))
        reply=f"Order #{cur.lastrowid} placed successfully. Status: PLACED."
    elif intent=="track":
        o=con.execute("SELECT * FROM orders WHERE user_id=? ORDER BY id DESC LIMIT 1",(session["user_id"],)).fetchone()
        reply=f"Your latest order is #{o['id']} — {o['status']}." if o else "I couldn't find an order for your account."
    elif intent=="cancel":
        o=con.execute("SELECT * FROM orders WHERE user_id=? AND status='PLACED' ORDER BY id DESC LIMIT 1",(session["user_id"],)).fetchone()
        if o:
            con.execute("UPDATE orders SET status='CANCELLED' WHERE id=?",(o["id"],))
            reply=f"Order #{o['id']} has been cancelled."
        else: reply="I couldn't find a PLACED order that can be cancelled."
    else:
        ctx="\n\n".join(f"[{fn}]\n{c}" for c,fn,score in retrieve(msg))
        result=llm_answer(msg,ctx)
        if isinstance(result, tuple):
            reply,inp,out=result
        else: reply=result

    con.execute("""INSERT INTO messages(chat_id,role,content,intent,input_tokens,output_tokens,estimated_cost,created_at)
                   VALUES(?,?,?,?,?,?,?,?)""",(cid,"user",msg,intent,inp,0,0,now()))
    con.execute("""INSERT INTO messages(chat_id,role,content,intent,input_tokens,output_tokens,estimated_cost,created_at)
                   VALUES(?,?,?,?,?,?,?,?)""",(cid,"assistant",reply,intent,0,out,estimate_cost(inp,out),now()))
    con.execute("UPDATE chats SET updated_at=?, title=? WHERE id=?",(now(),msg[:40],cid))
    con.commit(); con.close()
    return jsonify({"reply":reply,"intent":intent})

@app.route("/admin/login", methods=["GET","POST"])
def admin_login():
    if request.method=="POST":
        if request.form["email"]==os.getenv("ADMIN_EMAIL","admin@example.com") and request.form["password"]==os.getenv("ADMIN_PASSWORD","admin123"):
            session["admin"]=True; return redirect("/admin")
        flash("Invalid admin login.")
    return render_template("admin_login.html")

@app.route("/admin/logout")
def admin_logout():
    session.pop("admin",None); return redirect("/admin/login")

@app.route("/admin")
@admin_required
def admin():
    con=db()
    stats=con.execute("""SELECT
      COALESCE(SUM(input_tokens),0) inp, COALESCE(SUM(output_tokens),0) out,
      COALESCE(SUM(estimated_cost),0) cost,
      COUNT(DISTINCT chat_id) chats, COUNT(*) msgs
      FROM messages""").fetchone()
    users=con.execute("""SELECT u.id,u.name,u.email,COUNT(DISTINCT c.id) chats,
      COALESCE(SUM(m.input_tokens+m.output_tokens),0) tokens,
      COALESCE(SUM(m.estimated_cost),0) cost
      FROM users u LEFT JOIN chats c ON c.user_id=u.id LEFT JOIN messages m ON m.chat_id=c.id
      GROUP BY u.id ORDER BY u.id DESC""").fetchall()
    docs=con.execute("SELECT * FROM documents ORDER BY id DESC").fetchall()
    con.close()
    return render_template("admin.html",stats=stats,users=users,docs=docs)

@app.route("/admin/upload", methods=["POST"])
@admin_required
def upload():
    f=request.files.get("file")
    if not f or not f.filename: return redirect("/admin")
    safe=Path(f.filename).name
    path=UPLOADS/(str(uuid.uuid4())+"_"+safe)
    f.save(path)
    try:
        text=extract_text(path)
        con=db(); con.execute("INSERT INTO documents(filename,path,content,created_at) VALUES(?,?,?,?)",(safe,str(path),text,now())); con.commit(); con.close()
        flash("Document uploaded and indexed.")
    except Exception as e:
        if path.exists(): path.unlink()
        flash("Upload failed: "+str(e))
    return redirect("/admin")

@app.route("/admin/delete/<int:did>", methods=["POST"])
@admin_required
def delete_doc(did):
    con=db(); d=con.execute("SELECT * FROM documents WHERE id=?",(did,)).fetchone()
    if d:
        con.execute("DELETE FROM documents WHERE id=?",(did,)); con.commit()
        try: Path(d["path"]).unlink(missing_ok=True)
        except: pass
    con.close(); return redirect("/admin")

@app.route("/admin/user/<int:uid>")
@admin_required
def user_detail(uid):
    con=db()
    u=con.execute("SELECT * FROM users WHERE id=?",(uid,)).fetchone()
    rows=con.execute("""SELECT c.id,c.title,c.updated_at,COUNT(m.id) messages,
                        COALESCE(SUM(m.input_tokens+m.output_tokens),0) tokens,
                        COALESCE(SUM(m.estimated_cost),0) cost
                        FROM chats c LEFT JOIN messages m ON m.chat_id=c.id
                        WHERE c.user_id=? GROUP BY c.id ORDER BY c.updated_at DESC""",(uid,)).fetchall()
    con.close()
    return render_template("user_detail.html",u=u,rows=rows)

if __name__=="__main__":
    app.run(debug=True)
