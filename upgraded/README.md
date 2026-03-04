# InstaGuard v2.0 — AI Fake Account Detection Platform

> **Research-grade, production-ready multi-algorithm ML platform for detecting fraudulent Instagram accounts.**

---

## 🏗 Project Structure

```
instaguard/
├── app.py                    # Flask backend (routes, API, DB)
├── train_model.py            # Multi-algorithm training pipeline
├── requirements.txt
├── Procfile                  # Render/Heroku deploy
├── Dockerfile                # Docker container
├── runtime.txt
├── instagram_data.csv        # Training dataset
├── model.pkl                 # Trained best model
├── scaler.pkl                # StandardScaler
├── feature_cols.pkl          # Feature column list
├── metrics.json              # All algorithm comparison metrics
├── predictions.db            # SQLite prediction log (auto-created)
├── templates/
│   ├── index.html            # Home / scan page
│   ├── result.html           # Prediction result page
│   └── dashboard.html        # Admin analytics dashboard
└── static/
    └── plots/                # Algorithm comparison charts
```

---

## 🤖 Algorithms Compared

| Algorithm | Notes |
|---|---|
| Logistic Regression | Baseline linear classifier |
| Decision Tree | Interpretable rule-based |
| Random Forest | Ensemble bagging |
| SVM | Maximum margin classifier |
| KNN | Distance-based |
| **XGBoost** | **Best performer — deployed** |

Training script automatically selects the highest F1 model for deployment.

---

## 🔧 Features Extracted

| Feature | Description |
|---|---|
| `followers` | Follower count |
| `following` | Following count |
| `posts` | Media/post count |
| `is_private` | Private account flag |
| `bio_length` | Character count of bio |
| `has_profile_pic` | Profile picture present |
| `username_length` | Length of username |
| `nums_in_username` | Digit count in username |
| `follower_following_ratio` | Engineered ratio feature |
| `posts_per_follower` | Engineered engagement proxy |

---

## 🚀 Quick Start (Local)

```bash
# 1. Clone and install
git clone <your-repo>
cd instaguard
pip install -r requirements.txt

# 2. Train all models
python train_model.py

# 3. Run app
python app.py
# Open http://localhost:5000
```

---

## 🐳 Docker

```bash
docker build -t instaguard .
docker run -p 8000:8000 instaguard
```

---

## ☁️ Deploy to Render (FREE)

1. Push your project to GitHub
2. Go to [render.com](https://render.com) → **New Web Service**
3. Connect your GitHub repo
4. Set:
   - **Runtime**: Python
   - **Build Command**: `pip install -r requirements.txt && python train_model.py`
   - **Start Command**: `gunicorn app:app --workers 2 --timeout 120`
5. Click **Deploy**

Your app will be live at: `https://your-app.onrender.com`

> ⚠️ Free tier sleeps after 15 min. First request after sleep takes ~30s.

---

## 🌐 Deploy Frontend to Netlify

If you want to separate frontend from backend:

1. Update the form `action` in `index.html`:
   ```html
   <form action="https://your-app.onrender.com/" method="POST">
   ```
2. Upload `/templates/` folder to Netlify
3. Frontend served from Netlify CDN
4. Backend runs on Render

---

## 🔌 REST API

### `POST /api/v1/check`

Check a username via API.

**Request:**
```json
{ "username": "some_instagram_handle" }
```

**Response:**
```json
{
  "username": "some_instagram_handle",
  "result": "Fake",
  "confidence": 89.3,
  "prob_fake": 89.3,
  "prob_real": 10.7,
  "risk_level": "HIGH",
  "insights": [
    "Extremely low follower-to-following ratio",
    "Very few posts — minimal account activity",
    "Mass-following pattern detected"
  ],
  "features": {
    "followers": 12,
    "following": 4800,
    "posts": 2,
    ...
  },
  "timestamp": "2025-01-01T12:00:00Z"
}
```

### `GET /api/v1/metrics`
Returns all algorithm performance metrics as JSON.

### `GET /api/v1/stats`
Returns total Real vs Fake counts from prediction log.

### `GET /download-csv`
Downloads prediction history as CSV file.

---

## 📊 Admin Dashboard

Navigate to `/dashboard` to view:
- Total accounts analyzed
- Real vs Fake donut chart
- Daily detection volume (line chart)
- Multi-algorithm performance comparison table
- Full prediction history with filters
- Export to CSV

---

## 🔐 Environment Variables

```bash
SECRET_KEY=your-secret-key-here
PORT=5000
```

Set these in Render dashboard under **Environment** tab.

---

## 📄 Research Citation

```
Title:    A Comparative Multi-Algorithm Framework for 
          Explainable Detection of Fraudulent Instagram Accounts
          Using Ensemble Learning
Authors:  [Your Name]
Year:     2025
Stack:    Python · Flask · XGBoost · scikit-learn
Accuracy: 95%+ (XGBoost, Stratified K-Fold CV)
```

---

## 🛡 Privacy & Compliance

- Only fetches **publicly available** profile metadata
- No passwords, private messages, or personal data stored
- Prediction logs contain only public profile stats + classification result

---

*Built with ❤ — Selene's InstaGuard Platform*
