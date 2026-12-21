"""Independent, diagnostic-only decimal placement evidence."""
import cv2
import numpy as np


def verify_decimal_evidence(image, family, digit_count=None, debug_dir=None):
    if image is None or image.size == 0:
        return {"classification":"uncertain","supported":False,"reasons":["missing_window"]}
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image.copy()
    h,w=gray.shape
    if h<18 or w<35:
        return {"classification":"uncertain","supported":False,"reasons":["low_resolution"]}
    reasons=[]; supporting=[]; contradictory=[]
    result={"displayFamily":family,"rawDigitSequence":None,"ocrDecimalPosition":None,"visualDecimalPosition":None,"alternativeDecimalPositions":[],"classification":"uncertain","finalWheelComplete":False,"foregroundPolarity":None,"backgroundContrast":None,"separatorEvidence":None,"decimalPointEvidence":None,"supportingObservations":supporting,"contradictoryObservations":contradictory,"uncertaintyReasons":reasons,"supported":False}
    if family=="mechanical":
        n=digit_count or 6; pitch=w/max(n,1); band=gray[int(.18*h):int(.84*h),:]
        if band.size==0:return result
        means=[]; chroma=[]
        for i in range(n):
            x1=max(0,int(i*pitch+pitch*.18));x2=min(w,int((i+1)*pitch-pitch*.18))
            cell=band[:,x1:x2]
            if cell.size: means.append(float(np.median(cell))); 
            if image.ndim==3 and cell.size:
                lab=cv2.cvtColor(image[int(.18*h):int(.84*h),x1:x2],cv2.COLOR_BGR2LAB); chroma.append(float(np.linalg.norm(np.median(lab[:,:,1:],axis=(0,1)))))
        if len(means)==n and n>=3:
            contrast=abs(means[-1]-float(np.median(means[:-1])))
            chroma_delta=abs(chroma[-1]-float(np.median(chroma[:-1]))) if len(chroma)==n else 0.0
            edges=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3); sep=[]
            for i in range(1,n):
                x=min(w-1,max(0,round(i*pitch)));sep.append(float(np.mean(np.abs(edges[:,max(0,x-1):min(w,x+2)]))))
            sep_mean=float(np.mean(sep)) if sep else 0
            complete=bool(np.mean(gray[:max(1,int(.08*h)),:])<250 and np.mean(gray[-max(1,int(.08*h)):,:])<250)
            result.update(finalWheelComplete=complete,foregroundPolarity="mixed_or_contrasting" if contrast>18 else "uniform",backgroundContrast=round(contrast,2),separatorEvidence=round(sep_mean,2))
            if contrast>28 or chroma_delta>12:supporting.append("final wheel differs in luminance or chroma")
            if sep_mean>15:supporting.append("inter-wheel edge structure present")
            if contrast<=10:contradictory.append("final wheel background resembles preceding wheels")
            if not complete:reasons.append("display_vertical_extent_may_be_clipped")
            reasons.append("contrast alone does not establish tenths-wheel meaning")
            result["classification"]="tenths_candidate" if (contrast>28 or chroma_delta>12) and sep_mean>8 and complete else "whole_candidate" if contrast<=10 and complete else "uncertain"
            # Current visual cues do not include a validated explicit scale-marking detector.
            result["supported"] = False
        else: reasons.append("insufficient wheel geometry")
        if debug_dir:
            import pathlib
            root=pathlib.Path(debug_dir);root.mkdir(parents=True,exist_ok=True)
            x=int((n-1)*pitch);cv2.imwrite(str(root/'final_wheel_region.png'),image[:,x:])
            _,mask=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU);cv2.imwrite(str(root/'mechanical_foreground.png'),mask)
            cv2.imwrite(str(root/'mechanical_background.png'),cv2.bitwise_not(mask))
    elif family=="digital":
        blur=cv2.GaussianBlur(gray,(3,3),0);_,bw=cv2.threshold(blur,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        comps=[]
        for polarity,binary in (("dark_on_light",bw),("light_on_dark",cv2.bitwise_not(bw))):
            count,labels,stats,cents=cv2.connectedComponentsWithStats(binary,8)
            for i in range(1,count):
                x,y,cw,ch,area=stats[i]
                if 2<=area<=max(8,int(.025*h*w)) and cw<=max(8,int(.12*w)) and ch<=max(8,int(.25*h)):
                    baseline=y+ch
                    if baseline>=h*.55:
                        comps.append({"box":[int(x),int(y),int(cw),int(ch)],"area":int(area),"polarity":polarity,"betweenCells":bool(x>w*.12 and x<w*.92),"baselineRatio":round(baseline/h,3)})
        plausible=[c for c in comps if c['betweenCells'] and c['baselineRatio']>.68]
        result.update(decimalPointEvidence={"candidates":comps,"plausibleCount":len(plausible)})
        if len(plausible)==1:
            result["classification"]="digital_point_candidate";result["visualDecimalPosition"]=None; supporting.append("small baseline component may be decimal point");reasons.append("component could also be dust or display noise")
        elif not comps and np.all(gray[ int(.65*h):,:] < 245):
            result["classification"]="digital_no_point_candidate";contradictory.append("no compact baseline component detected");reasons.append("absence is inconclusive if obscured or clipped")
        else:
            reasons.append("decimal point evidence ambiguous")
        if debug_dir:
            import pathlib
            root=pathlib.Path(debug_dir);root.mkdir(parents=True,exist_ok=True);overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
            for c in comps:
                x,y,cw,ch=c['box'];cv2.rectangle(overlay,(x,y),(x+cw,y+ch),(0,255,0) if c in plausible else (0,0,255),1)
            cv2.imwrite(str(root/'decimal_point_components.png'),overlay)
    else: reasons.append("unknown display family")
    return result
