import json, argparse
from pathlib import Path
import cv2
from ocr_engine import run_ocr
from field_extractor import extract_fields, normalize, FIELDS
from core import baseline

def main(root):
    rows=json.loads((root/'manifest.json').read_text()); cache=root/'ocr_cache'; cache.mkdir(exist_ok=True); counts={m:{f:[0,0,0] for f in FIELDS} for m in ('regex','enhanced')}
    for i,r in enumerate(rows):
        p=cache/(Path(r['image']).stem+'.json')
        if p.exists(): lines=json.loads(p.read_text())
        else:
            lines=run_ocr(cv2.imread(str(root/r['image'])))['lines']; tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(lines)); tmp.replace(p)
        if r['split']=='test':
            for m,pred in [('regex',baseline(lines)),('enhanced',extract_fields(lines))]:
                for f in FIELDS:
                    a=normalize(pred.get(f,''),f); b=normalize(r['truth'][f],f); c=counts[m][f]; c[0]+=int(bool(a) and a==b); c[1]+=int(bool(a) and a!=b); c[2]+=int(bool(b) and a!=b)
        print(f'{i+1}/{len(rows)}',flush=True)
    report={}
    for m,fields in counts.items():
        report[m]={}
        for f,(tp,fp,fn) in fields.items():
            report[m][f]=dict(precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn),tp=tp,fp=fp,fn=fn)
    print(json.dumps(report,indent=2)); (root/'benchmark.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset',default='dataset_v3'); a=p.parse_args(); main(Path(a.dataset))
