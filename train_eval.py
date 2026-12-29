import argparse,json,joblib,cv2
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from core import *
p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('--model',default='model.joblib');a=p.parse_args()
path=Path(a.manifest); rows=json.loads(path.read_text()); groups=[r['group'] for r in rows]
tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(rows,groups=groups))
records=[]
for r in rows:
    im=cv2.imread(str(path.parent/r['image']))
    if im is None:raise ValueError(r['image'])
    records.append((ocr(preprocess(im)),r['fields']))
model=train([records[i] for i in tr]);joblib.dump(model,a.model)
report={}
for name,fn in [('regex',baseline),('ml',lambda l:predict(model,l))]:
    report[name]={}
    for f in FIELDS:
        tp=fp=fnn=0
        for i in te:
            lines,truth=records[i]; pred=normalize(fn(lines).get(f),f); gold=normalize(truth.get(f),f)
            tp+=bool(pred and pred==gold);fp+=bool(pred and pred!=gold);fnn+=bool(gold and pred!=gold)
        report[name][f]={'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fnn),'f1':2*tp/max(1,2*tp+fp+fnn),'support':tp+fnn}
print(json.dumps({'train_groups':len(set(groups[i] for i in tr)),'test_groups':len(set(groups[i] for i in te)),'test_images':len(te),'metrics':report},indent=2))
