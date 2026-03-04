"""
InstaGuard - Instagram Fake Account Detection Platform
Deploy-ready version with Instaloader + manual fallback
"""

import os, json, pickle, sqlite3, csv, io
from datetime import datetime
import numpy as np
from flask import Flask, request, render_template, jsonify, Response

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "instaguard-secret-2025")
DB_PATH = os.path.join(os.path.dirname(__file__), "predictions.db")

# ── Load ML Artifacts ──────────────────────────────────────────
BASE = os.path.dirname(__file__)
model  = pickle.load(open(os.path.join(BASE, "model.pkl"),  "rb"))
scaler = pickle.load(open(os.path.join(BASE, "scaler.pkl"), "rb"))

try:
    FEATURE_COLS = pickle.load(open(os.path.join(BASE, "feature_cols.pkl"), "rb"))
except:
    FEATURE_COLS = ["followers","following","posts","is_private","bio_length",
                    "has_profile_pic","username_length","nums_in_username",
                    "follower_following_ratio","posts_per_follower"]

try:
    METRICS = json.load(open(os.path.join(BASE, "metrics.json")))
except:
    METRICS = {}

# ── Database ───────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                username     TEXT NOT NULL,
                result       TEXT NOT NULL,
                confidence   REAL NOT NULL,
                risk_level   TEXT NOT NULL,
                followers    INTEGER,
                following    INTEGER,
                posts        INTEGER,
                is_private   INTEGER,
                bio_length   INTEGER,
                has_pic      INTEGER,
                username_len INTEGER,
                nums_in_name INTEGER,
                ff_ratio     REAL,
                source       TEXT DEFAULT 'auto',
                timestamp    DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()

init_db()

# ── Feature helpers ────────────────────────────────────────────
def build_features(followers, following, posts, is_private,
                   bio_length, has_pic, uname):
    ff_ratio = followers / (following + 1)
    pf_ratio = posts     / (followers + 1)
    return {
        "followers":               followers,
        "following":               following,
        "posts":                   posts,
        "is_private":              int(is_private),
        "bio_length":              bio_length,
        "has_profile_pic":         int(has_pic),
        "username_length":         len(uname),
        "nums_in_username":        sum(c.isdigit() for c in uname),
        "follower_following_ratio": ff_ratio,
        "posts_per_follower":      pf_ratio,
    }

def classify(fd):
    vec    = np.array([fd.get(c, 0) for c in FEATURE_COLS], dtype=float).reshape(1,-1)
    scaled = scaler.transform(vec)
    prob   = float(model.predict_proba(scaled)[0][1])
    pred   = int(model.predict(scaled)[0])
    conf   = round(prob*100 if pred==1 else (1-prob)*100, 1)
    risk   = "HIGH" if prob>=0.75 else ("MEDIUM" if prob>=0.45 else "LOW")
    return pred, conf, prob, risk

def get_insights(fd, pred):
    tips = []
    if fd["follower_following_ratio"] < 0.05 and pred==1:
        tips.append("Extremely low follower-to-following ratio (typical bot pattern)")
    if fd["posts"] < 5 and pred==1:
        tips.append("Very few posts — minimal account activity detected")
    if fd["nums_in_username"] >= 4:
        tips.append("High number of digits in username (common in auto-generated accounts)")
    if not fd["has_profile_pic"]:
        tips.append("No profile picture detected")
    if fd["bio_length"] < 10:
        tips.append("Incomplete or missing bio")
    if fd["following"] > 4000 and fd["followers"] < 300:
        tips.append("Mass-following pattern with very few followers")
    if not tips:
        tips = ["Healthy follower ratio and account activity",
                "Profile appears complete and authentic"] if pred==0 else \
               ["Multiple suspicious profile characteristics detected"]
    return tips[:3]

def log_pred(username, result, conf, risk, fd, source="auto"):
    with get_db() as conn:
        conn.execute("""INSERT INTO predictions
            (username,result,confidence,risk_level,followers,following,posts,
             is_private,bio_length,has_pic,username_len,nums_in_name,ff_ratio,source)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (username, result, conf, risk,
             fd["followers"], fd["following"], fd["posts"], fd["is_private"],
             fd["bio_length"], fd["has_profile_pic"], fd["username_length"],
             fd["nums_in_username"], fd["follower_following_ratio"], source))
        conn.commit()

# ── Routes ─────────────────────────────────────────────────────
@app.route("/", methods=["GET","POST"])
def index():
    if request.method != "POST":
        return render_template("index.html", error=None)

    username = request.form.get("username","").strip().lstrip("@")
    if not username:
        return render_template("index.html", error="Please enter a username.")

    fd, source = None, "auto"

    # ── Try Instaloader first ──────────────────────────────────
    try:
        import instaloader
        L = instaloader.Instaloader(
            download_pictures=False, download_videos=False,
            download_video_thumbnails=False, download_geotags=False,
            download_comments=False, save_metadata=False,
            compress_json=False, quiet=True
        )
        profile = instaloader.Profile.from_username(L.context, username)
        fd = build_features(
            profile.followers, profile.followees, profile.mediacount,
            profile.is_private, len(profile.biography or ""),
            bool(profile.profile_pic_url), profile.username
        )
        source = "auto"
    except Exception:
        # ── Instaloader blocked — show manual form ─────────────
        return render_template("index.html",
            error=None,
            show_manual=True,
            username=username
        )

    return _show_result(username, fd, source)


@app.route("/manual", methods=["POST"])
def manual():
    """User fills in profile stats manually when Instaloader is blocked."""
    try:
        username   = request.form.get("username","unknown").strip().lstrip("@")
        followers  = int(request.form.get("followers", 0))
        following  = int(request.form.get("following", 0))
        posts      = int(request.form.get("posts", 0))
        is_private = int(request.form.get("is_private", 0))
        bio_length = int(request.form.get("bio_length", 0))
        has_pic    = int(request.form.get("has_pic", 0))
    except ValueError:
        return render_template("index.html",
            error="Please fill all fields with valid numbers.",
            show_manual=True, username=request.form.get("username",""))

    fd = build_features(followers, following, posts, is_private,
                        bio_length, has_pic, username)
    return _show_result(username, fd, "manual")


def _show_result(username, fd, source):
    pred, conf, prob, risk = classify(fd)
    insights    = get_insights(fd, pred)
    result_text = "Fake" if pred==1 else "Real"
    log_pred(username, result_text, conf, risk, fd, source)
    return render_template("result.html",
        username=username, result=result_text,
        confidence=conf, risk=risk,
        prob_fake=round(prob*100,1), prob_real=round((1-prob)*100,1),
        insights=insights, features=fd,
        source=source,
        complaint_link=(
            f"https://cybercrime.gov.in/Webform/complaint.aspx?username={username}"
            if pred==1 else None
        )
    )


@app.route("/dashboard")
def dashboard():
    with get_db() as conn:
        rows   = conn.execute("SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 200").fetchall()
        totals = conn.execute("SELECT result,COUNT(*) cnt FROM predictions GROUP BY result").fetchall()
        recent = conn.execute(
            "SELECT DATE(timestamp) day,COUNT(*) cnt FROM predictions "
            "GROUP BY day ORDER BY day DESC LIMIT 14"
        ).fetchall()
    total = sum(r["cnt"] for r in totals)
    fake  = next((r["cnt"] for r in totals if r["result"]=="Fake"), 0)
    real  = next((r["cnt"] for r in totals if r["result"]=="Real"), 0)
    return render_template("dashboard.html",
        rows=rows, total=total, fake=fake, real=real,
        daily_labels=json.dumps([r["day"] for r in reversed(list(recent))]),
        daily_counts=json.dumps([r["cnt"] for r in reversed(list(recent))]),
        metrics=METRICS
    )


@app.route("/download-csv")
def download_csv():
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM predictions ORDER BY timestamp DESC").fetchall()
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id","username","result","confidence","risk_level",
                "followers","following","posts","source","timestamp"])
    for r in rows:
        w.writerow([r["id"],r["username"],r["result"],r["confidence"],
                    r["risk_level"],r["followers"],r["following"],
                    r["posts"],r["source"],r["timestamp"]])
    out.seek(0)
    return Response(out, mimetype="text/csv",
                    headers={"Content-Disposition":"attachment;filename=predictions.csv"})


@app.route("/api/v1/check", methods=["POST"])
def api_check():
    data     = request.get_json(force=True)
    username = (data.get("username") or "").strip().lstrip("@")
    if not username:
        return jsonify({"error":"username required"}), 400
    # Accept manual feature dict from API too
    if "followers" in data:
        fd = build_features(
            int(data.get("followers",0)), int(data.get("following",0)),
            int(data.get("posts",0)),     int(data.get("is_private",0)),
            int(data.get("bio_length",0)),int(data.get("has_pic",1)), username
        )
        source = "manual"
    else:
        try:
            import instaloader
            L = instaloader.Instaloader(quiet=True)
            p = instaloader.Profile.from_username(L.context, username)
            fd = build_features(p.followers, p.followees, p.mediacount,
                                p.is_private, len(p.biography or ""),
                                bool(p.profile_pic_url), p.username)
            source = "auto"
        except Exception as e:
            return jsonify({"error": str(e),
                            "hint": "Pass profile stats manually in request body"}), 500

    pred, conf, prob, risk = classify(fd)
    result_text = "Fake" if pred==1 else "Real"
    log_pred(username, result_text, conf, risk, fd, source)
    return jsonify({
        "username": username, "result": result_text,
        "confidence": conf, "prob_fake": round(prob*100,1),
        "prob_real": round((1-prob)*100,1), "risk_level": risk,
        "insights": get_insights(fd, pred),
        "features": {k: round(v,4) if isinstance(v,float) else v for k,v in fd.items()},
        "source": source,
        "timestamp": datetime.utcnow().isoformat()+"Z"
    })


@app.route("/api/v1/metrics")
def api_metrics():
    return jsonify(METRICS)

@app.route("/api/v1/stats")
def api_stats():
    with get_db() as conn:
        rows = conn.execute("SELECT result,COUNT(*) cnt FROM predictions GROUP BY result").fetchall()
    return jsonify({r["result"]: r["cnt"] for r in rows})

@app.route("/health")
def health():
    return jsonify({"status":"ok","model":"XGBoost","version":"2.1"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
