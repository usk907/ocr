"""Heuristic physical digit-count diagnostics; never changes OCR output."""
import cv2
import numpy as np


def estimate_digit_count(image, minimum=3, maximum=7):
    if image is None or image.size == 0 or not minimum <= maximum <= 10:
        return {"estimatedCount": None, "alternatives": [], "uncertain": True, "reasons": ["invalid_window"]}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    if min(gray.shape) < 12:
        return {"estimatedCount": None, "alternatives": [], "uncertain": True, "reasons": ["window_too_small"]}
    # Flat/glare-only windows cannot establish physical wheel count or coverage.
    if float(np.percentile(gray, 95) - np.percentile(gray, 5)) < 8:
        return {"estimatedCount": None, "alternatives": [], "uncertain": True,
                "reasons": ["insufficient_contrast"], "completeness": None,
                "firstClipped": None, "lastClipped": None}
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4)).apply(gray)
    variants=[]
    for mode in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, b=cv2.threshold(cv2.GaussianBlur(gray,(3,3),0),0,255,mode+cv2.THRESH_OTSU)
        variants.append((b, "light_on_dark" if mode == cv2.THRESH_BINARY else "dark_on_light"))
    scores=[]
    for count in range(minimum,maximum+1):
        pitch=gray.shape[1]/count
        if pitch<4: continue
        # Aggregate vertical ink and edge evidence; digit interiors need not be connected.
        per_variant=[]
        for b, polarity in variants:
            occ=np.mean(b>0,axis=0).astype(np.float32)
            edge=np.mean(np.abs(cv2.Sobel(b,cv2.CV_32F,1,0,ksize=3)),axis=0)
            signal=occ+edge/(edge.max()+1e-6)*.35
            vals=[]; bounds=[0]
            for k in range(1,count):
                center=round(k*pitch); radius=max(1,round(.22*pitch))
                lo=max(bounds[-1]+max(2,round(.48*pitch)),center-radius); hi=min(gray.shape[1]-1,center+radius)
                if hi<=lo: cut=center
                else: cut=lo+int(np.argmin(signal[lo:hi+1]))
                bounds.append(cut)
            bounds.append(gray.shape[1])
            widths=np.diff(bounds)
            valley=float(np.mean([signal[x] for x in bounds[1:-1]])) if count>1 else 1
            balance=float(np.std(widths)/(np.mean(widths)+1e-6))
            per_variant.append((1.0-valley-.25*balance,bounds, float(np.mean(occ)),polarity))
        best=max(per_variant,key=lambda x:x[0]); scores.append({"count":count,"score":round(float(best[0]),4),"boundaries":best[1],"foregroundRatio":round(best[2],4),"pitch":round(pitch,2),"polarity": best[3]})
    scores.sort(key=lambda x:x['score'],reverse=True)
    if not scores:return {"estimatedCount":None,"alternatives":[],"uncertain":True,"reasons":["no_feasible_count"]}
    # Partition endpoints are imposed by construction, not observed display edges.
    # Keep clipping/coverage unknown until independent localization establishes them.
    uncertain=len(scores)<2 or scores[0]['score']-scores[1]['score']<.035
    return {"estimatedCount":None if uncertain else scores[0]['count'],"alternatives":scores[:3],"uncertain":uncertain,"reasons":["count_scores_close"] if uncertain else [],"completeness":None,"firstClipped":None,"lastClipped":None,"foregroundPolarity":scores[0]['polarity'],"characterPitch":scores[0]['pitch']}
