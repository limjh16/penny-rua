import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

LIVE = Path("/dev/shm/oak-nav-bb/cloud.npz")


def load_frame(path=LIVE):
    with np.load(path, allow_pickle=False) as src:
        data = {k: src[k].copy() for k in src.files}
    if int(data["width"]) * int(data["height"]) != len(data["xyz"]):
        raise ValueError("Organized RGB-D cloud required")
    return data


def check_fresh(frame, max_age=1.5):
    age = time.time() - float(frame["timestamp"])
    if not 0 <= age <= max_age:
        raise ValueError(f"Camera data stale or clock invalid: {age:.3f}s")
    return age


def features(frame):
    h, w = int(frame["height"]), int(frame["width"])
    rgb = frame["rgb"].reshape(h, w, -1)[..., :3].copy()
    xyz = frame["xyz"].reshape(h, w, 3)
    good = np.isfinite(xyz).all(axis=2) & (xyz[..., 2] > .35) & (xyz[..., 2] < 5.)
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    detector = cv2.ORB_create(nfeatures=3000, fastThreshold=12)
    keys, desc = detector.detectAndCompute(gray, good.astype(np.uint8)*255)
    if desc is None:
        raise ValueError("No textured valid-depth features")
    points, descriptors = [], []
    for key, descriptor in zip(keys, desc):
        x, y = map(lambda n: int(round(n)), key.pt)
        patch = xyz[max(0,y-1):min(h,y+2), max(0,x-1):min(w,x+2)].reshape(-1,3)
        patch = patch[np.isfinite(patch).all(axis=1) & (patch[:,2] > .35) & (patch[:,2] < 5.)]
        if len(patch) < 5:
            continue
        p = np.median(patch, axis=0)
        if np.max(np.linalg.norm(patch-p,axis=1)) > .08:
            continue
        points.append(p)
        descriptors.append(descriptor)
    if len(points) < 30:
        raise ValueError("Too few depth-supported scene features")
    return np.asarray(points,dtype=float), np.asarray(descriptors,dtype=np.uint8)


def rigid(a, b):
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a-ca).T @ (b-cb))
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    return r, cb-r@ca


def robust_rigid(a, b, threshold=.04):
    if len(a) < 25:
        raise ValueError("Fewer than 25 paired depth features")
    rng = np.random.default_rng(90210)
    best = np.zeros(len(a),dtype=bool)
    for _ in range(500):
        ix = rng.choice(len(a),3,replace=False)
        if min(np.linalg.norm(np.cross(q[1]-q[0],q[2]-q[0])) for q in (a[ix],b[ix])) < 1e-4:
            continue
        r,t = rigid(a[ix],b[ix])
        inside = np.linalg.norm(a@r.T+t-b,axis=1) < threshold
        if inside.sum() > best.sum():
            best = inside
    if best.sum() < 25 or best.mean() < .35:
        raise ValueError(f"Static-scene consensus too weak: {best.sum()}/{len(a)}")
    for _ in range(3):
        r,t = rigid(a[best],b[best])
        best = np.linalg.norm(a@r.T+t-b,axis=1) < threshold
        if best.sum() < 25:
            raise ValueError("Consensus lost during refinement")
    r,t = rigid(a[best],b[best])
    extent = np.linalg.svd(a[best]-a[best].mean(axis=0),compute_uv=False) / math.sqrt(best.sum())
    if extent[1] < .06:
        raise ValueError("Feature distribution insufficient for rotation measurement")
    residual = np.linalg.norm(a[best]@r.T+t-b[best],axis=1)
    return r,t,best,float(np.sqrt(np.mean(residual**2)))


def compare(reference, current, up):
    pa,da = features(reference)
    pb,db = features(current)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    forward = {m.queryIdx:m.trainIdx for pair in matcher.knnMatch(da,db,k=2)
               if len(pair)==2 for m,n in [pair] if m.distance < .72*n.distance}
    backward = {m.queryIdx:m.trainIdx for pair in matcher.knnMatch(db,da,k=2)
                if len(pair)==2 for m,n in [pair] if m.distance < .72*n.distance}
    pairs = [(i,j) for i,j in forward.items() if backward.get(j)==i]
    a,b = np.asarray([pa[i] for i,j in pairs]),np.asarray([pb[j] for i,j in pairs])
    r,t,inside,rms = robust_rigid(a,b)
    up = np.asarray(up,dtype=float)
    up /= np.linalg.norm(up)
    if up[1] > 0:
        raise ValueError("Expected upward floor normal in upright OAK frame")
    f = np.array([0.,0.,1.])
    ground_f = f-up*(f@up)
    ground_f /= np.linalg.norm(ground_f)
    right = np.cross(ground_f,up)
    new_f = r.T @ f
    new_right = r.T @ np.array([1.,0.,0.])
    yaw = math.atan2(-(new_f@right),new_f@ground_f)
    pitch = math.asin(np.clip(new_f@up,-1,1))-math.asin(np.clip(f@up,-1,1))
    initial_roll = math.atan2(np.array([1.,0.,0.])@up,np.array([1.,0.,0.])@right)
    roll = math.atan2(new_right@up,new_right@right)-initial_roll
    translation = -r.T @ t
    return dict(valid=True, yaw_left_deg=math.degrees(yaw), pitch_up_deg=math.degrees(pitch),
                roll_deg=math.degrees(math.remainder(roll,2*math.pi)),
                camera_translation_initial_frame_m=translation.tolist(), matches=len(pairs),
                inliers=int(inside.sum()), inlier_ratio=float(inside.mean()), residual_rms_m=rms,
                reference_sequence=int(reference["sequence"]), sequence=int(current["sequence"]),
                timestamp=float(current["timestamp"]),
                limitations="Scene-relative camera pose; not direct wheel/contact observation or calibrated board odometry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture",type=Path)
    group.add_argument("--compare",type=Path)
    parser.add_argument("--current",type=Path,default=LIVE)
    args = parser.parse_args()
    try:
        current = load_frame(args.current)
        age = check_fresh(current) if args.current==LIVE else None
        if args.capture:
            with urllib.request.urlopen("http://127.0.0.1:8080/api/state",timeout=2) as response:
                state = json.load(response)
            floor = state["stats"].get("floor")
            if state["stale"] or floor is None or floor["inlier_ratio"] < .2:
                raise ValueError("Fresh supported floor required for yaw reference")
            current["up"] = np.array(floor["normal"],dtype=float)
            args.capture.parent.mkdir(parents=True,exist_ok=True)
            with args.capture.open("wb") as dest:
                np.savez(dest,**current)
            print(json.dumps(dict(valid=True,captured=str(args.capture),sequence=int(current["sequence"]),age_s=age)))
        else:
            ref=load_frame(args.compare)
            result=compare(ref,current,ref["up"])
            result["age_s"]=age
            print(json.dumps(result,allow_nan=False))
    except (ValueError,KeyError,OSError,cv2.error) as exc:
        print(json.dumps(dict(valid=False,error=str(exc))))
        raise SystemExit(2)


if __name__=="__main__":
    main()
