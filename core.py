import re, cv2, numpy as np, pytesseract
import os

if os.name == "nt":
    tesseract_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.isfile(tesseract_path):
        pytesseract.pytesseract.tesseract_cmd = tesseract_path
from datetime import datetime
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
FIELDS=['vendor_name','invoice_number','date','total_amount']

def preprocess(im):
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); h,w=g.shape
    edges=cv2.Canny(cv2.GaussianBlur(g,(5,5),0),50,150)
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours,key=cv2.contourArea,reverse=True)[:10]:
        p=cv2.approxPolyDP(c,.02*cv2.arcLength(c,True),True)
        if len(p)==4 and cv2.contourArea(p)>.35*h*w and cv2.isContourConvex(p):
            q=p.reshape(4,2).astype('float32'); s=q.sum(1); d=np.diff(q,axis=1).ravel(); a,b,c,d=q[s.argmin()],q[d.argmin()],q[s.argmax()],q[d.argmax()]
            W=int(max(np.linalg.norm(a-b),np.linalg.norm(c-d))); H=int(max(np.linalg.norm(a-d),np.linalg.norm(b-c)))
            if min(W,H)>50: g=cv2.warpPerspective(g,cv2.getPerspectiveTransform(np.array([a,b,c,d]),np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]])),(W,H)); break
    k=max(15,(min(g.shape)//25)|1); bg=cv2.medianBlur(cv2.dilate(g,np.ones((k,k),np.uint8)),k)
    g=cv2.divide(g,np.maximum(bg,1),scale=255); g=cv2.fastNlMeansDenoising(g,None,10,7,21)
    g=cv2.createCLAHE(2,(8,8)).apply(g)
    mask=cv2.threshold(g,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    lines=cv2.HoughLinesP(mask,1,np.pi/180,60,minLineLength=max(30,g.shape[1]//8),maxLineGap=15)
    if lines is not None:
        angles=[np.degrees(np.arctan2(y2-y1,x2-x1)) for x1,y1,x2,y2 in lines.reshape(-1,4) if x2>x1 and abs(np.degrees(np.arctan2(y2-y1,x2-x1)))<25]
        if angles:
            h,w=g.shape; g=cv2.warpAffine(g,cv2.getRotationMatrix2D((w/2,h/2),float(np.median(angles)),1),(w,h),borderValue=255)
    return g

def ocr(im):
    d=pytesseract.image_to_data(im,config='--psm 6',output_type=pytesseract.Output.DICT); groups={}
    for i,t in enumerate(d['text']):
        if t.strip(): groups.setdefault(tuple(d[k][i] for k in ['block_num','par_num','line_num']),[]).append(i)
    return [{'text':' '.join(d['text'][i] for i in ids),'x':min(d['left'][i] for i in ids)/im.shape[1],'y':min(d['top'][i] for i in ids)/im.shape[0],'confidence':float(np.mean([float(d['conf'][i]) for i in ids]))/100} for ids in groups.values()]
DATE=r'\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\b'
AMOUNT=r'(?<!\w)\d[\d,]*\.\d{2}\b'
ID=r'\b[A-Za-z0-9][A-Za-z0-9/-]*\d[A-Za-z0-9/-]*\b'
def normalize(v,f):
    v=str(v or '').strip()
    if f=='total_amount':
        try:return format(float(re.sub(r'[^\d.]','',v)),'.2f')
        except ValueError:return ''
    if f=='date':
        for fmt in ['%Y-%m-%d','%Y/%m/%d','%d/%m/%Y','%d-%m-%Y','%d.%m.%Y','%d/%m/%y','%d-%m-%y']:
            try:return datetime.strptime(v,fmt).date().isoformat()
            except ValueError:pass
    return ' '.join(v.casefold().split())
def candidates(lines):
    for i,l in enumerate(lines):
        t=l['text']; prev=lines[i-1]['text'].lower() if i else ''; low=t.lower()
        vals={t.strip()}
        vals.update(m.group() for pat in [DATE,AMOUNT,ID] for m in re.finditer(pat,t))
        if ':' in t: vals.add(t.split(':',1)[1].strip())
        for v in sorted(vals):
            if not v:continue
            feat={'x':l['x'],'y':l['y'],'confidence':l['confidence'],'length':len(v),'whole':v==t,'digits':sum(c.isdigit() for c in v)/len(v),'date_pattern':bool(re.fullmatch(DATE,v)),'amount_pattern':bool(re.fullmatch(AMOUNT,v)),'id_pattern':bool(re.fullmatch(ID,v))}
            for word in ['invoice','number','date','total','subtotal','tax','due','vendor','bill','receipt','amount','balance','from']:
                feat['line_'+word]=word in low; feat['prev_'+word]=word in prev
            yield v,feat

def baseline(lines):
    out=dict.fromkeys(FIELDS,''); out['vendor_name']=lines[0]['text'] if lines else ''
    for l in lines:
        t=l['text']; low=t.lower()
        if 'invoice' in low:
            m=re.search(r'invoice\s*(?:no\.?|number|#|id)?\s*[:#-]?\s*('+ID+')',t,re.I)
            if m:out['invoice_number']=m[1]
        if 'date' in low and not out['date']:
            m=re.search(DATE,t)
            if m:out['date']=m[0]
        if 'total' in low and 'subtotal' not in low and 'sub total' not in low:
            m=re.findall(AMOUNT,t)
            if m:out['total_amount']=m[-1]
    return out

def train(records):
    X=[]; y=[]
    for lines,truth in records:
        for v,feat in candidates(lines):
            X.append(feat); y.append(next((f for f in FIELDS if normalize(v,f) and normalize(v,f)==normalize(truth.get(f,''),f)),'other'))
    return make_pipeline(DictVectorizer(),LogisticRegression(max_iter=1000,class_weight='balanced')).fit(X,y)
def predict(model,lines,threshold=.35):
    c=list(candidates(lines)); out=dict.fromkeys(FIELDS,'')
    if not c:return out
    p=model.predict_proba([x[1] for x in c]); classes=list(model.classes_)
    for f in FIELDS:
        if f in classes:
            j=classes.index(f); i=int(p[:,j].argmax())
            if p[i,j]>=threshold:out[f]=c[i][0]
    return out
