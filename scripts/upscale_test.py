import sys, json, os, cv2
from pathlib import Path
REPO=Path('A:/python_project'); sys.path.insert(0,str(REPO/'server'))
from tiling import detect_tiled
from ultralytics import YOLO
tag,w,scale=sys.argv[1],sys.argv[2],float(sys.argv[3])
male=[l.strip() for l in open(REPO/'web_test_images/truth/male_files.txt') if l.strip()]
C=REPO/'runs/scorecards/cache/pollen_yolo11s_1280_far_98941057b8'
web=json.load(open(C/'pred_web_cannabis.json')); neg=json.load(open(C/'pred_held_out_negatives2.json'))
mfiles=[REPO/k for k in web if os.path.basename(k) in male]; nfiles=[REPO/k for k in list(neg)[::3]]
m=YOLO(w)
def mx(p):
    im=cv2.imread(str(p))
    if scale!=1: im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    b,c,_=detect_tiled(m,im,tile=1280,overlap=0.2,conf=0.2,device=0)
    return max(list(c) or [0])
M=[mx(p) for p in mfiles]; N=[mx(p) for p in nfiles]
print('RESULT',tag,'x%g'%scale,' | '.join('t%.2f male %d/%d FA %d/%d (%.1f%%)'%(t,sum(x>=t for x in M),len(M),sum(x>=t for x in N),len(N),100*sum(x>=t for x in N)/len(N)) for t in (0.2,0.3,0.4,0.5,0.6)))
