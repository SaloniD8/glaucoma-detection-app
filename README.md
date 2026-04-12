# 👁️ DocSight — Glaucoma Screening

AI-powered glaucoma screening from fundus photographs using a Dual-Branch EfficientNet model with Test-Time Augmentation (TTA) and Grad-CAM explainability.

🔗 **Live Demo**: [https://huggingface.co/spaces/Salonideshmukh/DocSight-Glaucoma-Screening](https://huggingface.co/spaces/Salonideshmukh/DocSight-Glaucoma_v2)

---

## 🧠 Model Architecture

| Component | Details |
|---|---|
| Architecture | Dual-Branch EfficientNet-B2 + EfficientNet-B0 |
| AUC-ROC | **0.9731** |
| Decision Threshold | 0.614 |
| TTA Passes | 6 augmentation variants |
| Explainability | Grad-CAM heatmap overlay |

### How It Works
- **Branch 1 (EfficientNet-B2)** processes the full fundus image
- **Branch 2 (EfficientNet-B0)** processes a 40% center crop (optic disc region)
- Features are concatenated and classified by a shared head
- Test-Time Augmentation (flips, rotation, CLAHE, brightness) stabilizes predictions
- Grad-CAM highlights the regions influencing the model's decision

---

## 🚀 Usage

1. Open the app
2. Fill in patient details (name, age, eye side)
3. Upload a fundus camera image (`.jpg` / `.png`)
4. Click **Analyze** — get result + Grad-CAM in seconds

### Output
- **Probability score** (0–1)
- **Verdict**: Normal / Borderline / Glaucoma Suspect
- **Confidence level** and recommended action
- **Grad-CAM heatmap** showing attention areas

---

## 🏗️ Tech Stack

- **Backend**: FastAPI + Uvicorn
- **Deep Learning**: PyTorch, timm, pytorch-grad-cam
- **Preprocessing**: OpenCV, Albumentations
- **Deployment**: Docker on Hugging Face Spaces

---

## 📁 Project Structure
├── app.py                      # FastAPI server
├── model.py                    # Model architecture + inference
├── Dockerfile                  # Container setup
├── requirements.txt
├── best_glaucoma_model.pth     # Trained weights (Git LFS)
└── templates/
├── index.html              # Main UI
└── info.html               # About / info page

---

## ⚠️ Disclaimer

This tool is a **screening aid only** and does not replace clinical diagnosis by a qualified ophthalmologist. Always refer patients for formal IOP measurement and visual field testing.

---

## 👩‍💻 Made By

**Saloni Deshmukh**
🔗 [GitHub](https://github.com/SaloniD8)

---

## 📜 License

MIT License
