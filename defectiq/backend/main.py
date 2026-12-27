import io, uuid, base64
from datetime import datetime, timezone
from typing import List
import cv2, numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.ensemble import IsolationForest
from skimage.feature import hog
from PIL import Image

app=FastAPI(title="DefectIQ AI API",version="1.0.0")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])
history=[]
def read_image(data):
    try:
        a=np.array(Image.open(io.BytesIO(data)).convert("RGB"))
        if min(a.shape[:2])<64: raise ValueError("Minimum image size is 64x64.")
        return cv2.cvtColor(a,cv2.COLOR_RGB2BGR)
    except Exception as e: raise HTTPException(400,detail=str(e))
def features(img):
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); h,w=gray.shape; fs=[]; boxes=[]
    for y in range(0,max(1,h-63),32):
        for x in range(0,max(1,w-63),32):
            crop=gray[y:min(y+64,h),x:min(x+64,w)]
            if min(crop.shape)<32: continue
            crop=cv2.resize(crop,(64,64))
            fs.append(hog(crop,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2)))
            boxes.append((x,y,min(x+64,w),min(y+64,h)))
    if not fs: raise HTTPException(400,detail="Image too small for patch analysis.")
    return np.asarray(fs),boxes
@app.get("/")
def root(): return {"name":"DefectIQ AI API","status":"online","docs":"/docs"}
@app.get("/health")
def health(): return {"status":"healthy","model":"HOG + IsolationForest"}
@app.get("/history")
def get_history(): return {"items":history[-20:][::-1]}
@app.post("/analyze")
async def analyze(reference_images:List[UploadFile]=File(...),inspection_image:UploadFile=File(...)):
    if len(reference_images)<2: raise HTTPException(400,detail="Upload at least 2 normal reference images.")
    baseline=[]
    for f in reference_images[:12]:
        a=read_image(await f.read()); x,_=features(a); baseline.extend(x)
    if len(baseline)<10: raise HTTPException(400,detail="Not enough reference patches.")
    model=IsolationForest(n_estimators=120,contamination=.08,random_state=42).fit(np.asarray(baseline))
    test=read_image(await inspection_image.read()); x,boxes=features(test)
    scores=-model.score_samples(x); flags=model.predict(x)==-1
    h,w=test.shape[:2]; heat=np.zeros((h,w),np.float32)
    for s,(x1,y1,x2,y2) in zip(scores,boxes): heat[y1:y2,x1:x2]=np.maximum(heat[y1:y2,x1:x2],s)
    norm=cv2.normalize(heat,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    overlay=cv2.addWeighted(test,.58,cv2.applyColorMap(norm,cv2.COLORMAP_TURBO),.42,0)
    _,buf=cv2.imencode(".jpg",overlay); pct=float(flags.mean()*100)
    severity="Critical" if pct>=25 else "Moderate" if pct>=10 else "Low" if pct>2 else "Normal"
    out={"id":str(uuid.uuid4())[:8],"timestamp":datetime.now(timezone.utc).isoformat(),"filename":inspection_image.filename,"status":"Potential anomaly" if pct>2 else "No significant anomaly detected","severity":severity,"anomaly_percentage":round(pct,2),"patches_analyzed":len(x),"anomalous_patches":int(flags.sum()),"mean_anomaly_score":round(float(scores.mean()),4),"heatmap":"data:image/jpeg;base64,"+base64.b64encode(buf).decode(),"method":"HOG patch descriptors + Isolation Forest","note":"Unsupervised reference-based screening prototype. Not a certified industrial inspection system."}
    history.append({k:v for k,v in out.items() if k!="heatmap"}); return out
