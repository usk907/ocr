"""Bounded physical-window recovery for the experimental selection path."""
import re
import os
from pathlib import Path
from itertools import combinations

import cv2
import numpy as np

from analysis.decimal_wheel import analyze_decimal_wheel
from analysis.digit_count import estimate_digit_count
from analysis.odometer_localization import normalize_digit_box
from analysis.odometer_localization import rotation_matrix, inverse_transform_points
from analysis.supporting_wheels import supporting_wheels
from analysis.adaptive_reconstruction import adaptive_verification

MAX_PROPOSALS = 8
MAX_HYPOTHESES = 4


def emit_recovery(record):
    from analysis.diagnostics import diagnostic_print
    diagnostic_print(f"[OCR-TARGETED-RECOVERY] {record}", flush=True)


def warp_proposal(frame, points):
    points = normalize_digit_box(points)
    if points is None:
        return None
    tl, tr, br, bl = points
    w = (np.linalg.norm(tr-tl) + np.linalg.norm(br-bl)) / 2
    h = (np.linalg.norm(bl-tl) + np.linalg.norm(br-tr)) / 2
    if not 1.8 <= w/h <= 10 or min(w, h) < 9:
        return None
    fh, fw = frame.shape[:2]
    if np.any(points < 0) or np.any(points[:, 0] > fw-1) or np.any(points[:, 1] > fh-1):
        return None
    width, height = max(32, round(80*w/h)), 80
    dst = np.float32([[0,0], [width-1,0], [width-1,height-1], [0,height-1]])
    matrix = cv2.getPerspectiveTransform(points, dst)
    image = cv2.warpPerspective(frame, matrix, (width, height), flags=cv2.INTER_CUBIC)
    return {"image": image, "sourceBox": points.tolist(), "matrix": matrix.tolist(),
            "inverseMatrix": np.linalg.inv(matrix).tolist(),
            "sourceDimensions": {"height": fh, "width": fw}}


def rectangular_panels(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    edges = cv2.Canny(gray, 45, 130)
    contours, _ = cv2.findContours(cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8)),
                                  cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    _, binary = cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    extra,_=cv2.findContours(cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)),
                            cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    contours=list(contours)+list(extra)
    panels = []
    area = gray.size
    for contour in contours:
        a = cv2.contourArea(contour)
        if not area*.0007 <= a <= area*.18:
            continue
        rect = cv2.minAreaRect(contour)
        w,h = sorted(rect[1], reverse=True)
        if h < 9 or not 2 <= w/h <= 9 or a/(w*h) < .72:
            continue
        poly = cv2.approxPolyDP(contour, .025*cv2.arcLength(contour, True), True)
        if len(poly) == 4 and cv2.isContourConvex(poly):
            box = poly.reshape(4,2).astype(np.float32)
        elif a/(w*h)>=.82:
            box = cv2.boxPoints(rect)
        else:
            continue
        center = box.mean(axis=0)
        angle = np.arctan2(box[:,1]-center[1], box[:,0]-center[0])
        box = box[np.argsort(angle)]
        # Start at the top-left extreme, preserving polygon winding.
        box = np.roll(box, -np.argmin(box.sum(axis=1)), axis=0)
        panels.append((a, box))
    panels.sort(key=lambda item:item[0], reverse=True)
    return [box for _,box in panels[:16]]


def align_visible_glyphs(proposal):
    """Rectify a measured row of similarly sized foreground components."""
    image=proposal["image"]
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    _,binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    components=[]
    for mask in (binary,255-binary):
        _,_,stats,_=cv2.connectedComponentsWithStats(mask)
        for x,y,cw,ch,area in stats[1:]:
            if (h*.28<=ch<=h*.90 and 2<=cw<=ch*1.1
                    and area>=h*w*.003 and cw<=w*.24):
                components.append((x+cw/2,y+ch/2,cw,ch))
    if len(components)<5:
        return None
    median_h=float(np.median([c[3] for c in components]))
    components=[c for c in components if .70*median_h<=c[3]<=1.35*median_h]
    components.sort()
    distinct=[]
    for component in components:
        if distinct and component[0]-distinct[-1][0]<median_h*.30:
            if component[3]>distinct[-1][3]:
                distinct[-1]=component
        else:
            distinct.append(component)
    if not 5<=len(distinct)<=7:
        return None
    points=np.asarray(distinct)
    steps=np.diff(points[:,0])
    pitch=float(np.median(steps))
    if np.std(steps)>pitch*.23 or pitch<median_h*.25 or pitch>median_h*1.4:
        return None
    slope,intercept=np.polyfit(points[:,0],points[:,1],1)
    if np.max(np.abs(points[:,1]-(slope*points[:,0]+intercept)))>median_h*.16:
        return None
    left,right=points[0,0]-pitch*.50,points[-1,0]+pitch*.50
    y1,y2=slope*left+intercept,slope*right+intercept
    quad=np.float32([[left,y1-median_h*.62],[right,y2-median_h*.62],
                    [right,y2+median_h*.62],[left,y1+median_h*.62]])
    aligned=warp_proposal(image,quad)
    if aligned is None:
        return None
    matrix=np.asarray(aligned["matrix"])@np.asarray(proposal["matrix"])
    source_box=inverse_transform_points(quad,proposal["matrix"])
    return dict(proposal,image=aligned["image"],matrix=matrix.tolist(),
                inverseMatrix=np.linalg.inv(matrix).tolist(),sourceBox=source_box.tolist(),
                method="aligned_glyph_row",visibleGlyphCount=len(distinct),
                glyphComponents=points.tolist())


def generate_proposals(trials, oriented, preferred_orientation):
    seeds,marker_seeds = [],[]
    for trial in trials:
        if trial.family != "full":
            continue
        for detection in trial.detections:
            text = str(detection.get("text", ""))
            tokens = re.findall(r"(?<!\d)\d{4,7}(?:\.\d)?(?!\d)", text)
            if not tokens or detection.get("confidence", 0) < .65:
                continue
            if re.search(r"(?:km/h|rpm|\d:\d)", text, re.I):
                continue
            if re.search(r"[A-Za-z]",text) and not re.fullmatch(
                    r"\s*(?:(?:ODO|TOTAL)\s*)?\d{4,7}(?:\.\d)?\s*(?:km|m|mi|miles)?\s*",
                    text,re.I):
                continue
            points = normalize_digit_box(detection.get("box", []))
            if points is None:
                continue
            raw = max(tokens, key=len)
            association = bool(re.search(r"ODO|TOTAL|km\b", text, re.I))
            row_center=points.mean(axis=0)
            axis=points[1]-points[0]
            row_width=float(np.linalg.norm(axis))
            row_height=float(np.linalg.norm(points[3]-points[0]))
            axis=axis/max(1,row_width)
            normal=np.array([-axis[1],axis[0]])
            for label in trial.detections:
                if not re.fullmatch(r"\s*(?:ODO|TOTAL|km|mi|miles)\s*",str(label.get("text","")),re.I):
                    continue
                label_box=normalize_digit_box(label.get("box",[]))
                if label_box is None:
                    continue
                delta=label_box.mean(axis=0)-row_center
                if abs(delta@normal)<=row_height*2 and abs(delta@axis)<=row_width/2+row_height*3:
                    association=True
            score = (association, len(raw.replace(".", "")) >= 5,
                     trial.orientation == preferred_orientation, detection["confidence"])
            seeds.append((score, trial, raw, points, association))
            marker=re.fullmatch(r"\s*(\d{1,3})/(\d{6,7})\s*",text)
            if marker and trial.evidence.get("dial"):
                marker_seeds.append((trial,raw,points,len(marker.group(1))))
    seeds.sort(key=lambda item:item[0], reverse=True)
    proposals, seen = [], set()
    # Reserve budget for physical panels and edge recovery.
    for pad in (0.,):
        for _, trial, raw, points, associated in seeds[:2]:
            frame = oriented(trial.orientation)
            tl,tr,br,bl = points.copy()
            if pad:
                if len(raw.replace(".", "")) not in (4,5):
                    continue
                tr = tr + (tr-tl)*pad
                br = br + (br-bl)*pad
            # Tight vertical extent removes unrelated lettering and bezel.
            quad = np.float32([tl,tr,br,bl])
            key = (trial.orientation, tuple(quad.round(0).ravel()))
            if key in seen:
                continue
            seen.add(key)
            proposal = warp_proposal(frame, quad)
            if proposal:
                proposals.append(dict(proposal, parent=trial, seedRaw=raw, associated=associated,
                                      method="trailing_boundary" if pad else "tight_ocr", orientation=trial.orientation))
            if len(proposals) >= MAX_PROPOSALS:
                return proposals
    for proposal in list(proposals):
        aligned=align_visible_glyphs(proposal)
        if aligned is not None:
            proposals.append(aligned)
    for trial,raw,points,prefix_count in marker_seeds[:1]:
        tl,tr,br,bl=points.copy()
        top,bottom=tr-tl,br-bl
        trim=(prefix_count+.5)/(prefix_count+len(raw)+1)
        tl=tl+trim*top
        bl=bl+trim*bottom
        tr=tr+top/len(raw)
        br=br+bottom/len(raw)
        proposal=warp_proposal(oriented(trial.orientation),np.float32([tl,tr,br,bl]))
        if proposal is not None:
            proposal=dict(proposal,parent=trial,seedRaw=raw,associated=False,
                          method="separated_instrument_marker",orientation=trial.orientation)
            proposals.append(proposal)
            aligned=align_visible_glyphs(proposal)
            if aligned is not None:
                proposals.append(aligned)
    # Rectangular proposals must contain an existing row center, or have
    # enough aligned foreground structure to be a plausible display.
    for trial in sorted((t for t in trials if t.family=="full"),
                        key=lambda t:t.orientation!=preferred_orientation):
        frame = oriented(trial.orientation)
        seed_points = [p.mean(axis=0) for _,t,_,p,_ in seeds if t is trial]
        for box in rectangular_panels(frame):
            if seed_points and not any(cv2.pointPolygonTest(box, tuple(map(float,p)), False)>=0 for p in seed_points):
                continue
            proposal = warp_proposal(frame, box)
            if proposal is None:
                continue
            evidence = estimate_digit_count(proposal["image"])
            if not evidence.get("alternatives"):
                continue
            proposals.append(dict(proposal, parent=trial, seedRaw="", associated=False,
                                  method="rectangular_panel", orientation=trial.orientation))
            if len(proposals)>=6:
                break
        if len(proposals)>=6:
            break
    for _,trial,raw,points,associated in seeds[:2]:
        frame=oriented(trial.orientation)
        n=len(raw.replace(".",""))
        if n not in (4,5,7):
            continue
        for side in ("left","right"):
            tl,tr,br,bl=points.copy()
            if n==7:
                # Remove an instrument marking only when its observed glyph
                # height is inconsistent with the remainder of the row.
                from analysis.adaptive_reconstruction import _layout
                original=warp_proposal(frame,points)
                if original is None:
                    continue
                cells,_=_layout(original["image"],7)
                if not cells or any(s is None for _,_,s in cells):
                    continue
                heights=np.array([s["bounds"][3] for _,_,s in cells])
                edge=0 if side=="left" else -1
                if heights[edge]>=.70*np.median(heights[1:-1]):
                    continue
                if side=="left":
                    tl=tl+(tr-tl)/n
                    bl=bl+(br-bl)/n
                else:
                    tr=tr-(tr-tl)/n
                    br=br-(br-bl)/n
            elif side=="left":
                tl=tl-(tr-tl)*.22
                bl=bl-(br-bl)*.22
            else:
                tr=tr+(tr-tl)*.22
                br=br+(br-bl)*.22
            proposal=warp_proposal(frame,np.float32([tl,tr,br,bl]))
            if proposal:
                proposals.append(dict(proposal,parent=trial,seedRaw=raw,associated=associated,
                                      method="aligned_edge_recovery",orientation=trial.orientation))
            if len(proposals)>=MAX_PROPOSALS:
                return proposals
    return proposals


def fuse_aligned(ocr_digits, wheel, adaptive):
    """At most two visible substitutions on one shared segmentation grid."""
    if wheel.get("status") != "ok" or len(ocr_digits) != len(wheel.get("digits","")):
        return []
    boundaries = adaptive.get("segmentationBoundaries")
    if boundaries != wheel.get("boundaries"):
        return []
    changed = []
    for index, (a,b) in enumerate(zip(ocr_digits,wheel["digits"])):
        if a==b:
            continue
        cell = adaptive.get("cells",[])[index]
        if (not cell.get("reliable") or cell.get("visualDigit") != b
                or wheel["digitSupport"][index] < .80 or wheel["digitMargins"][index] < .50):
            continue
        changed.append(index)
    if not changed or len(changed)>2:
        return []
    hypotheses=[]
    for size in range(1,len(changed)+1):
        for positions in combinations(changed,size):
            alternatives=list(ocr_digits)
            for index in positions:
                alternatives[index]=wheel["digits"][index]
            hypotheses.append({"digits":"".join(alternatives),"changed":list(positions),
                               "method":"aligned_digit_fusion","boundaries":boundaries})
    return hypotheses[:MAX_HYPOTHESES]


def evaluate_proposals(proposals, recognize):
    """Generate actual observations, keeping labels out of inference."""
    crops, origins = [], []
    for index,proposal in enumerate(proposals):
        debug=os.getenv("OCR_RECOVERY_DEBUG_DIR")
        if debug:
            root=Path(debug)
            root.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(root/f"proposal_{index}_{proposal['method']}.png"),proposal["image"])
        crops.extend((proposal["image"],cv2.rotate(proposal["image"],cv2.ROTATE_180)))
        origins.extend(((proposal,False,"original"),(proposal,True,"original")))
    for proposal in proposals[:4]:
        gray=cv2.cvtColor(proposal["image"],cv2.COLOR_BGR2GRAY)
        enhanced=cv2.cvtColor(cv2.createCLAHE(clipLimit=2.,tileGridSize=(4,4)).apply(gray),
                              cv2.COLOR_GRAY2BGR)
        crops.extend((enhanced,cv2.rotate(enhanced,cv2.ROTATE_180)))
        origins.extend(((proposal,False,"contrast"),(proposal,True,"contrast")))
    if not crops:
        return []
    output = recognize(crops)
    observations = []
    for index,(text,score) in enumerate(zip(output.txts,output.scores)):
        match = re.fullmatch(r"\s*(?:(?:ODO|TOTAL)\s*)?(\d{5,6}(?:\.\d)?)\s*(?:km|m)?\s*", str(text), re.I)
        if match is None or score < .85:
            continue
        proposal,half_turn,preprocessing=origins[index]
        crop = crops[index]
        digits = match.group(1).replace(".","")
        if not 5<=len(digits)<=6:
            continue
        count = estimate_digit_count(crop)
        # Account for the explicitly applied half turn in the provenance.
        h,w = crop.shape[:2]
        matrix = np.asarray(proposal["matrix"])
        if half_turn:
            matrix = np.array([[-1,0,w-1],[0,-1,h-1],[0,0,1.]])@matrix
        observation = dict(proposal, image=crop, text=match.group(1), raw=digits, score=float(score),
                           count=count, halfTurn=half_turn, preprocessing=preprocessing,matrix=matrix.tolist(),
                           inverseMatrix=np.linalg.inv(matrix).tolist())
        box = [[0,0],[w-1,0],[w-1,h-1],[0,h-1]]
        observation["decimal"] = analyze_decimal_wheel(crop,box,num_digits=len(digits))
        observations.append(observation)
    return observations


def original_bounds(observation):
    dims=observation["sourceDimensions"]
    orientation=observation["orientation"]
    width,height=dims["width"],dims["height"]
    if orientation in (1,2):
        width,height=height,width
    matrix,_=rotation_matrix(width,height,orientation)
    points=inverse_transform_points(observation["sourceBox"],matrix)
    return np.r_[points.min(axis=0),points.max(axis=0)]


def same_display(a,b):
    a,b=original_bounds(a),original_bounds(b)
    extent=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    intersection=float(np.prod(extent))
    area_a=float(np.prod(a[2:]-a[:2]))
    area_b=float(np.prod(b[2:]-b[:2]))
    return intersection/max(1,min(area_a,area_b))>=.80


def recover_display(best, trials, oriented, recognize, build_trial):
    """Select only supported observations; retain the existing reading otherwise."""
    rivals=any(t.value is not None and t.value!=best.value for t in trials)
    missing_wheel=best.evidence.get("dial") and best.pick.get("digits") in (5,6)
    missing_wheel = missing_wheel or any(
        t.value==best.value and t.pick.get("digits")!=best.pick.get("digits") for t in trials)
    emit_recovery({"status":"eligibility","rivals":rivals,"missingWheel":bool(missing_wheel),
                   "value":best.value,"trial":best.name})
    if (best.value is not None and not rivals and not missing_wheel
            and not best.odo.get("requiresReview",best.odo.get("level")!="high")):
        return best
    proposals = generate_proposals(trials,oriented,best.orientation)
    observations = evaluate_proposals(proposals,recognize)
    emit_recovery({"status":"localized","proposals":len(proposals),"readings":len(observations)})
    cache, supported = {}, []
    adaptive_cache={}
    existing = {t.pick.get("raw") for t in trials if t.pick}
    for observation in observations:
        parent=observation["parent"]
        raw=observation["raw"]
        if not any(raw in s or s in raw for s in existing if s and min(len(raw),len(s))>=4):
            if not observation["associated"] and best.value is not None:
                continue
        crop=observation["image"]
        h,w=crop.shape[:2]
        box=[[0,0],[w-1,0],[w-1,h-1],[0,h-1]]
        six_decimal=analyze_decimal_wheel(crop,box,num_digits=6)
        mechanical = (any(t.evidence.get("dial") for t in trials)
                      and (six_decimal["status"]=="decimal" or (
                          len(raw)==6 and parent.evidence.get("dial")
                          and parent.pick.get("decimal_status") in ("whole","ambiguous","decimal"))))
        wheel = supporting_wheels(crop,6,mechanical=mechanical,cache=cache)
        observation["wheel"]=wheel
        adaptive = {}
        if wheel.get("status")=="ok":
            adaptive = adaptive_verification(crop, wheel["digits"],adaptive_cache)
            observation["adaptive"]=adaptive
            for alternative in fuse_aligned(raw,wheel,adaptive):
                original_score=adaptive_verification(crop,raw,adaptive_cache).get("ocrSequenceDice",0)
                alternative_score=adaptive_verification(crop,alternative["digits"],adaptive_cache).get("ocrSequenceDice",0)
                if alternative_score>=original_score+.02:
                    raw=alternative["digits"]
                    observation.update(raw=raw,text=raw,method=alternative["method"])
                    observation["fusion"]={**alternative,"originalSequenceDice":original_score,
                                           "alternativeSequenceDice":alternative_score}
        # A missing terminal wheel is observed separately in the same frame.
        if (len(raw)==5 and wheel.get("digits","").startswith(raw)
                and len(wheel.get("digits",""))==6 and mechanical
                and min(wheel.get("digitSupport",[0]))>=.80
                and min(wheel.get("digitMargins",[0]))>=.50):
            left,right=wheel["boundaries"][-2:]
            _,top,_,bottom=wheel["panel"]
            terminal=recognize([crop[top:bottom,left:right]])
            digit,confidence=next(iter(zip(terminal.txts,terminal.scores)),("",0))
            if digit.strip()==wheel["digits"][-1] and confidence>=.90:
                raw=wheel["digits"]
                observation.update(raw=raw,text=raw,method="observed_terminal_wheel",decimal=six_decimal)
        debug = os.getenv("OCR_RECOVERY_DEBUG_DIR")
        if debug:
            root = Path(debug)
            root.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(root/f"window_{len(supported)}_{observation['orientation']}_{int(observation['halfTurn'])}_{raw}.png"),
                        observation["image"])
        agreed = wheel.get("digits")==raw and min(wheel.get("digitSupport",[0]))>=.80 and min(wheel.get("digitMargins",[0]))>=.50
        # Direct OCR candidates need independent wheel support for a decimal
        # recovery. Digital integer recovery needs explicit display association.
        count_agrees=observation["count"].get("estimatedCount")==len(raw)
        linked = raw in existing
        repeated = (observation["score"]>=.95 and linked and count_agrees
                    and len(raw)>=best.pick.get("digits",0) and any(
            other["raw"]==raw and other["score"]>=.95
            and other["orientation"]!=observation["orientation"] and same_display(observation,other)
            for other in observations))
        fresh_existing = (linked and count_agrees and observation["score"]>=.98
                          and len(raw)==best.pick.get("digits") and raw!=best.pick.get("raw")
                          and observation["preprocessing"]=="contrast"
                          and any(other["raw"]==raw and other["score"]>=.98
                                  and same_display(observation,other) for other in observations
                                  if other is not observation))
        qualifies = (agreed or repeated or fresh_existing or observation["method"] in (
                         "observed_terminal_wheel","aligned_digit_fusion")
                     or (observation["associated"] and linked and count_agrees))
        emit_recovery({k:observation[k] for k in (
            "text","raw","score","orientation","method","matrix","inverseMatrix",
            "sourceDimensions","sourceBox","halfTurn","preprocessing","count","decimal","wheel")} |
            {"status":"supported" if qualifies else "unconfirmed","linked":linked})
        if not qualifies:
            continue
        trial = build_trial(parent, observation["image"], observation["text"], observation["score"], trials)
        if trial.value is None:
            continue
        trial.evidence["targeted_recovery"]={
            k:observation[k] for k in ("method","matrix","inverseMatrix","sourceDimensions",
                                      "sourceBox","halfTurn","raw","score","count","decimal","wheel")}
        trial.provenance["transformations"]={"type":"perspective_then_optional_halfturn",
            "matrix":observation["matrix"],"inverse_matrix":observation["inverseMatrix"]}
        trial.provenance["parent_frame_id"]=(parent.provenance or {}).get("frame_id")
        supported.append(trial)
    if not supported:
        return best
    candidate=max(supported,key=lambda t:(t.pick.get("analog_tenths",False), t.odo.get("ocrConfidence",0)))
    if candidate.value!=best.value:
        return candidate
    return best

