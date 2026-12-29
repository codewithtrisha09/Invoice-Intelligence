import argparse,json,random
from pathlib import Path
import cv2,numpy as np

def generate(n,root):
    root.mkdir(parents=True,exist_ok=True); rng=random.Random(42); nr=np.random.default_rng(42); records=[]
    for i in range(n):
        group=i%12; layout=group%4; vendor=f'{["Amber","Cedar","Nova","Orion","Maple","Atlas","Lotus","River","Pine","Solar","Coral","Silver"][group]} Technologies'; inv=f'INV-{group:02}-{i:05}'; day=rng.randint(1,28); date=f'2026-12-{day:02}'; total=rng.randint(100,9000); truth=dict(vendor_name=vendor,invoice_number=inv,date=date,total_amount=f'{total:.2f}')
        im=np.full((1000,800,3),255,np.uint8)
        def text(t,x,y,size=.8): cv2.putText(im,t,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,(25,25,25),2,cv2.LINE_AA)
        text(vendor,40,80,1); text('INVOICE',40 if layout%2==0 else 510,150,1)
        x=40 if layout<2 else 340
        text('Invoice No: '+inv,x,230,.65); text('Date: '+(date if layout%2==0 else f'{day} December 2026'),x,280,.65)
        text('Description                 Amount',40,400); text('Professional services',40,480); text(str(total),560,480)
        text('Subtotal: '+str(total),350,650); text('Tax: 0',350,710); text('Grand Total: $'+str(total),350,790)
        kind=['clean','rotation','shadow','low_contrast','noise','perspective','combined'][(i//12)%7]
        if kind in ('rotation','combined'): im=cv2.warpAffine(im,cv2.getRotationMatrix2D((400,500),rng.choice([-8,7]),1),(800,1000),borderValue=(255,255,255))
        if kind in ('shadow','combined'): im=(im.astype(float)*np.linspace(.48,1,800)[None,:,None]).astype(np.uint8)
        if kind=='low_contrast': im=cv2.convertScaleAbs(im,alpha=.35,beta=140)
        if kind in ('noise','combined'): im=np.clip(im.astype(float)+nr.normal(0,8,im.shape),0,255).astype(np.uint8)
        if kind=='perspective': im=cv2.warpPerspective(im,cv2.getPerspectiveTransform(np.float32([[0,0],[799,0],[799,999],[0,999]]),np.float32([[35,45],[760,0],[790,950],[0,999]])),(800,1000),borderValue=(210,210,210))
        name=f'{i:05}.png'; cv2.imwrite(str(root/name),im); records.append(dict(image=name,group=group,layout=layout,split='test' if layout==3 else 'train',distortion=kind,truth=truth))
    (root/'manifest.json').write_text(json.dumps(records,indent=2)); print(f'Generated {n} invoices in {root}')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--count',type=int,default=84); p.add_argument('--output',default='dataset_v3'); a=p.parse_args(); generate(a.count,Path(a.output))
