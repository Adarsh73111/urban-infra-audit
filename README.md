<div align="center">

# 🏙️ Urban Infrastructure Audit System

**AI-powered infrastructure damage detection and compliance reporting**  
*Computer Vision · RAG · FastAPI · AWS · EfficientNet-B4*

[![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-red?style=flat-square&logo=pytorch)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com)
[![AWS](https://img.shields.io/badge/AWS-Deployed-orange?style=flat-square&logo=amazonaws)](https://aws.amazon.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9-blue?style=flat-square&logo=opencv)](https://opencv.org)

</div>

---

## 📸 Screenshots

<table>
  <tr>
    <td width="50%">
      <img src="https://github.com/Adarsh73111/urban-infra-audit/blob/main/screenshots/Screenshot%202026-06-06%20215459.png?raw=true" alt="Upload Interface" width="100%"/>
      <p align="center"><b>📷 Upload & Inspect</b></p>
    </td>
    <td width="50%">
      <img src="https://github.com/Adarsh73111/urban-infra-audit/blob/main/screenshots/Screenshot%202026-06-06%20215523.png?raw=true" alt="Inspection Result" width="100%"/>
      <p align="center"><b>🔍 AI Detection Result</b></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="https://github.com/Adarsh73111/urban-infra-audit/blob/main/screenshots/Screenshot%202026-06-06%20215523.png?raw=true" alt="Violation Notice" width="100%"/>
      <p align="center"><b>⚖️ Legal Violation Notice</b></p>
    </td>
    <td width="50%">
      <img src="https://github.com/Adarsh73111/urban-infra-audit/blob/main/screenshots/Screenshot%202026-06-06%20215544.png?raw=true" alt="Reports Dashboard" width="100%"/>
      <p align="center"><b>📋 Reports Dashboard</b></p>
    </td>
  </tr>
</table>

---

## 🎯 What It Does

A field inspector photographs a road, bridge, or public building. In seconds, the system:

1. **Detects** the type of infrastructure damage — crack, pothole, spalling, waterlogging, exposed rebar
2. **Scores** the severity from 1–5 using computer vision metrics (edge density, affected area, contrast)
3. **Retrieves** the exact National Building Code clause that applies using RAG
4. **Generates** a legally formatted violation notice with penalty amounts and compliance deadlines
5. **Uploads** the evidence image to AWS S3 for a permanent audit trail

> No manual inspection report writing. No looking up building codes.  
> **One photo → full compliance notice in under 3 seconds.**

---

## ✨ Features

- 🔍 **Real-time damage classification** — EfficientNet-B4 fine-tuned on 64,565 infrastructure images
- ⚖️ **RAG-powered legal compliance** — Retrieves NBC 2016, CPWD, IRC clauses automatically
- 📊 **Severity scoring** — 5-level scoring using affected area, edge density, and contrast analysis
- 🗂️ **S3 audit trail** — Every inspection image stored with metadata on AWS S3
- 📋 **Violation notices** — Penalty amounts, responsible authority, remediation timelines
- 📈 **Analytics dashboard** — Damage distribution and priority breakdown charts
- 🚀 **REST API** — Full FastAPI backend with `/inspect`, `/health`, `/stats` endpoints
- 🐳 **Docker support** — Single command deployment anywhere

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Browser / Client                      │
│              HTML Dashboard (port 3000)                  │
└──────────────────────────┬──────────────────────────────┘
                           │ POST /inspect
┌──────────────────────────▼──────────────────────────────┐
│                  FastAPI Backend (port 8000)             │
│                     src/api/main.py                      │
└──────┬──────────────────────────────────┬───────────────┘
       │                                  │
┌──────▼──────────┐              ┌────────▼────────────────┐
│   CV Pipeline   │              │      RAG Pipeline        │
│                 │              │                          │
│ Preprocessor   │              │  FAISS Vector Store      │
│ EfficientNet-B4 │              │  NBC Knowledge Base      │
│ SeverityScorer  │              │  Violation Generator     │
└──────┬──────────┘              └────────┬────────────────┘
       │                                  │
       └──────────────┬───────────────────┘
                      │
              ┌───────▼────────┐
              │    AWS S3       │
              │ Image Storage  │
              │ Model Weights  │
              └────────────────┘
```

---

## 🧠 Tech Stack

| Layer | Technology |
|---|---|
| CV Model | EfficientNet-B4 (PyTorch), fine-tuned on 64,565 images |
| Preprocessing | OpenCV 4.9, Albumentations |
| RAG | FAISS, sentence-transformers, LangChain 0.3 |
| Knowledge Base | NBC 2016, CPWD Specs, IRC Standards |
| Backend | FastAPI 0.111, Uvicorn |
| Storage | AWS S3 |
| Frontend | Vanilla HTML/CSS/JS, Chart.js |
| Training | Kaggle T4 GPU (free tier) |
| Deployment | AWS EC2 c7i-flex.large, Ubuntu 24.04 |

---

## 🚀 Quick Start

### Option 1 — Docker (Recommended)

```bash
git clone https://github.com/Adarsh73111/urban-infra-audit.git
cd urban-infra-audit

# Configure AWS credentials
cp .env.example .env
nano .env   # Add your AWS keys

# Build and run
docker-compose up --build

# Open dashboard
# http://localhost:3000
```

### Option 2 — Manual Setup

```bash
git clone https://github.com/Adarsh73111/urban-infra-audit.git
cd urban-infra-audit

# One-command setup
chmod +x setup.sh && ./setup.sh

# Activate environment
source venv/bin/activate

# Start API server (terminal 1)
cd src/api && python3 main.py

# Start frontend (terminal 2)
cd src/frontend && python3 -m http.server 3000

# Open http://localhost:3000
```

### Option 3 — AWS EC2 Deployment

```bash
# 1. Launch Ubuntu 24.04 EC2 (c7i-flex.large recommended)
# 2. Open ports 8000 and 3000 in Security Group
# 3. Connect via SSM Session Manager

git clone https://github.com/Adarsh73111/urban-infra-audit.git
cd urban-infra-audit
chmod +x setup.sh && ./setup.sh
```

---

## ⚙️ Configuration

Create a `.env` file in the project root (or copy from `.env.example`):

```env
AWS_REGION=ap-south-1
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
S3_RAW_IMAGES_BUCKET=urban-infra-raw-images
CONFIDENCE_THRESHOLD=0.5
TOP_K_RETRIEVAL=5
API_HOST=0.0.0.0
API_PORT=8000
```

> **Note:** The model weights (`best_model_v2.pth`) need to be placed in `models/checkpoints/`.  
> If you have AWS credentials configured, the setup script downloads them from S3 automatically.

---

## 📁 Project Structure

```
urban-infra-audit/
├── src/
│   ├── cv_pipeline/
│   │   ├── classifier.py         # EfficientNet-B4 inference
│   │   ├── preprocessor.py       # OpenCV image preprocessing
│   │   ├── severity_scorer.py    # 1-5 damage severity scoring
│   │   └── pipeline.py           # End-to-end CV orchestration
│   ├── rag_pipeline/
│   │   ├── vector_store.py       # FAISS vector store builder
│   │   └── rag_chain.py          # NBC clause retrieval + violation notices
│   ├── api/
│   │   └── main.py               # FastAPI REST API
│   └── frontend/
│       └── index.html            # Web dashboard (no framework)
├── data/
│   ├── rag_docs/                 # NBC, CPWD, IRC knowledge base text
│   └── faiss_index/              # Pre-built FAISS vector index
├── models/
│   └── checkpoints/              # Trained model weights (add here)
├── docs/
│   └── screenshots/              # Project screenshots
├── Dockerfile
├── docker-compose.yml
├── setup.sh                      # Automated setup script
├── requirements.txt
└── .env.example
```

---

## 🔌 API Reference

### `POST /inspect`

Upload an infrastructure image for full analysis.

```bash
curl -X POST http://localhost:8000/inspect \
  -F "file=@road_image.jpg" \
  -F "location=Rohini Sector 7" \
  -F "ward=Ward 42"
```

**Response:**
```json
{
  "inspection_id": "42da1ef8",
  "timestamp": "2026-06-06T16:18:02Z",
  "location": "Rohini Sector 7, Ward 42",
  "cv_result": {
    "classification": {
      "damage_class": "crack",
      "confidence": 0.9999
    },
    "severity": {
      "score": 2,
      "label": "Moderate",
      "affected_area_pct": 53.73
    },
    "priority": "LOW",
    "action_required": false
  },
  "violation_notice": {
    "violation_detected": true,
    "legal_basis": {
      "applicable_clause": "NBC Clause 6.1.4 / CPWD 14.1",
      "responsible_authority": "PWD Structural Division",
      "remediation_timeline": "48 hours for assessment, 30 days for repair",
      "penalty_if_delayed": "Rs. 25,000 + repair cost recovery"
    },
    "recommended_action": "Engage structural engineer for assessment",
    "compliance_deadline": "2026-06-08 16:18 UTC"
  },
  "s3_image_url": "s3://bucket/inspections/42da1ef8/road_image.jpg"
}
```

### `GET /health`
Returns system status — CV pipeline, RAG chain, timestamp.

### `GET /stats`
Returns total inspection count from S3.

### `GET /docs`
Interactive Swagger UI (auto-generated by FastAPI).

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| Training images | 1,500 (balanced, 500 per class) |
| Validation accuracy | **99.77%** |
| Real-world accuracy | ~89% |
| Inference time | < 2 seconds on CPU |
| Model size | 74.5 MB |
| Architecture | EfficientNet-B4 + custom 2-layer classifier head |
| Training platform | Kaggle T4 GPU (free) |
| Training time | ~90 minutes |

**Damage classes:** `crack` · `pothole` · `no_damage` · `exposed_rebar` · `spalling` · `waterlogging`

---

## 🗃️ Dataset

| Source | Images | Coverage |
|---|---|---|
| Concrete Crack Images (Kaggle) | 40,000 | Surface cracks |
| Concrete & Pavement Cracks | 30,000 | Pavement damage |
| India Pothole Dataset (RDD2022) | 1,530 | Indian road potholes |
| India Road Damage | 7,706 | General road damage |
| Pothole Detection Dataset | 329 | Potholes |
| **Total organised** | **64,565** | 3 splits: train/val/test |

All datasets are publicly available on Kaggle under open licenses.

---

## 🏛️ Knowledge Base (RAG)

The RAG system retrieves from real Indian regulatory documents:

| Document | Coverage |
|---|---|
| National Building Code of India 2016 | Structural safety, load requirements |
| CPWD Specifications 2019 | Concrete repair methodology, cost estimates |
| IRC:37 | Flexible pavement design |
| IRC:116 | Pothole repair specifications |
| IRC:SP:16 | Surface drainage manual |
| BIS IS:456-2000 | Reinforced concrete code |
| MCD Penalty Schedule | Fines and compliance timelines |

---

## 🛠️ Training Your Own Model

The model was trained on Kaggle using a free T4 GPU. To retrain with your own data:

1. Organise your dataset using `src/cv_pipeline/organize_dataset.py`
2. Upload to S3: `aws s3 sync data/annotations/ s3://your-bucket/annotations/`
3. Open the Kaggle notebook (see `notebooks/` folder)
4. Add your AWS credentials as Kaggle Secrets (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)
5. Click **Run All** — trains in ~90 minutes, auto-uploads weights to S3

---

## 🌱 Roadmap

- [ ] Add spalling and waterlogging training data
- [ ] PDF violation notice generation with digital signatures
- [ ] WhatsApp integration for field inspectors (send photo → get notice)
- [ ] Multilingual output (Hindi, regional languages via AWS Polly)
- [ ] Mobile app wrapper (React Native)
- [ ] Integration with municipal complaint portals (MCGM, NDMC APIs)
- [ ] Batch processing for drone footage analysis

---

## 🤝 Contributing

Contributions are welcome. Areas that need the most help:

- **Training data** — Labelled images of spalling, waterlogging, exposed rebar
- **Testing** — Edge cases, adversarial inputs, performance benchmarks
- **Documentation** — API guides, deployment tutorials, video walkthroughs
- **Integrations** — Municipal portals, WhatsApp API, mobile apps

---

## 👨‍💻 Author

**Adarsh Misra** — [@Adarsh73111](https://github.com/Adarsh73111)

> Built entirely on AWS EC2 + Kaggle. No local machine was used in the development of this project.

---

## 🙏 Acknowledgments

- [EfficientNet](https://arxiv.org/abs/1905.11946) — Tan & Le, Google Brain (2019)
- [FAISS](https://github.com/facebookresearch/faiss) — Facebook AI Research
- [LangChain](https://langchain.com) — RAG pipeline framework
- Kaggle community — Open datasets that made this possible

---

<div align="center">
<br>
<i>⚠️ This is a portfolio/research project. Before production deployment, update all dependencies to their latest versions and conduct a full security audit.</i>
<br><br>
  
</div>

<div align="center">
<br>
<i>Built to make Indian cities safer, one inspection at a time. 🇮🇳</i>
<br><br>

⭐ **Star this repo if you found it useful!**

</div>
