# DefectIQ AI

Reference-based industrial surface anomaly detection prototype.

## Architecture
- `frontend/`: React + Vite dashboard, deployed on Vercel.
- `backend/`: FastAPI inference API, deployed on Render.
- Inference: HOG patch descriptors + Isolation Forest trained on uploaded normal reference images.

## How it works
1. Upload at least two known-good reference images.
2. Upload one inspection image with similar lighting and framing.
3. The backend extracts local HOG descriptors from image patches.
4. Isolation Forest learns the distribution of reference patches and scores inspection patches.
5. A heatmap overlay highlights unusual regions for human review.

## Important limitations
This is an educational research prototype, not a certified quality-control system. Results depend on consistent imaging conditions and representative normal reference images. The score is an anomaly indicator, not a calibrated probability of defect. Always have a human inspect flagged parts.

## Backend local setup
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

## Frontend local setup
```bash
cd frontend
npm install
npm run dev
```
Set `VITE_API_URL` to the backend URL at build time, or use Configure API in the app.
