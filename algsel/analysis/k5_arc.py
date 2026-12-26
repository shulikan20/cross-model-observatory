import json,os,sys
sys.path.insert(0,'analysis'); from k5_wild import *
for d,s in [("K5_arc",""),("K5_arckey","_key"),("K5_key2","_key")]:
    I=json.load(open(f"runs/{d}/items.json"));
    for o in ["none"]+T:
        p=f"runs/{d}/{o}{s}.json"
        if not os.path.exists(p): continue
        D=json.load(open(p))
        for t,S in D["scores"].items():
            if t not in I or len(I[t])!=len(S): print(d,o,t,"mismatch",len(S),len(I.get(t,[]))); continue
            A=[q[2] for q in I[t]]; m,a=measure(S,A); S=np.array(S); 
            pk=np.bincount(S.argmax(1),minlength=4)/len(S)
            print(f"{d:10}{o:10}{t:22} n={len(S)} marks %.3f [%.3f,%.3f]"%ci(m)," above %.3f [%.3f,%.3f]"%ci(a),"picks",pk.round(2), "key",np.bincount(A,minlength=4)/len(A))
