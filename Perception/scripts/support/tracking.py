"""Object masks, image correspondences and point/planar tracking."""
import gc
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]   # Perception/ (this file lives in Perception/scripts/support/)

class FaceTracker:
    def __init__(self,image,corners,size=(320,160)):
        self.size=size
        self.corners=np.array([[0,0],[size[0]-1,0],[size[0]-1,size[1]-1],[0,size[1]-1]],np.float32)
        self.initial=cv2.getPerspectiveTransform(self.corners,np.array(corners,np.float32))
        self.template=cv2.warpPerspective(image,np.linalg.inv(self.initial),size)
        self.gray=cv2.cvtColor(self.template,cv2.COLOR_BGR2GRAY)
        self.sift=cv2.SIFT_create(nfeatures=3000,contrastThreshold=.01)
        self.keypoints,self.descriptors=self.sift.detectAndCompute(self.gray,None)
        points=cv2.goodFeaturesToTrack(self.gray,maxCorners=64,qualityLevel=.02,minDistance=8)
        self.points=points[:,0].astype(np.float32)

    def project(self,H,points=None):
        return cv2.perspectiveTransform((self.corners if points is None else points)[None].astype(np.float32),H)[0]

    def locate(self,image,guess=None,refine=True,minimum=8,scale=2):
        offset=np.zeros(2)
        if guess is not None:
            polygon=self.project(guess);low=np.floor(polygon.min(axis=0)-30).astype(int);high=np.ceil(polygon.max(axis=0)+30).astype(int)
            low=np.maximum(low,0);high=np.minimum(high,image.shape[1::-1])
            if np.any(high-low<20):return None
            image=image[low[1]:high[1],low[0]:high[0]];offset=low
        enlarged=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None,fx=scale,fy=scale)
        keys,descriptors=self.sift.detectAndCompute(enlarged,None)
        if descriptors is None or len(keys)<minimum:return None
        pairs=cv2.BFMatcher().knnMatch(self.descriptors,descriptors,k=2)
        matches=[a for a,b in pairs if a.distance<.8*b.distance]
        unique={}
        for m in sorted(matches,key=lambda x:x.distance):unique.setdefault(m.trainIdx,m)
        matches=list(unique.values())
        if len(matches)<minimum:return None
        a=np.array([self.keypoints[m.queryIdx].pt for m in matches]);b=np.array([keys[m.trainIdx].pt for m in matches])/scale+offset
        H,inliers=cv2.findHomography(a,b,cv2.RANSAC,2.)
        if H is None or inliers.sum()<minimum:return None
        area=abs(cv2.contourArea(self.project(H)))
        if not 200<area<50000 or not cv2.isContourConvex(self.project(H).astype(np.float32)):return None
        correlation=None
        if refine:
            patch=cv2.warpPerspective(image,np.linalg.inv(np.array([[1,0,-offset[0]],[0,1,-offset[1]],[0,0,1.]])@H),self.size)
            a_gray=cv2.equalizeHist(self.gray).astype(np.float32)/255
            b_gray=cv2.equalizeHist(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)).astype(np.float32)/255
            mask=np.zeros(self.gray.shape,np.uint8);mask[12:-12,12:-12]=255
            try:
                correlation,W=cv2.findTransformECC(a_gray,b_gray,np.eye(3,dtype=np.float32),cv2.MOTION_HOMOGRAPHY,
                    (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,60,1e-5),mask,5)
                if correlation>.65:H=H@W
            except cv2.error:pass
        return H,dict(inliers=int(inliers.sum()),matches=len(matches),correlation=None if correlation is None else float(correlation))

    def add_keyframe(self,image,H):
        patch=cv2.warpPerspective(image,np.linalg.inv(H),self.size)
        keys,descriptors=self.sift.detectAndCompute(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY),None)
        if descriptors is not None and len(self.keypoints)<1500:
            self.keypoints=list(self.keypoints)+list(keys)
            self.descriptors=np.vstack((self.descriptors,descriptors))

    def flow(self,previous,current,H):
        points=self.project(H,self.points).astype(np.float32)
        tracked,status,_=cv2.calcOpticalFlowPyrLK(previous,current,points[:,None],None,winSize=(21,21),maxLevel=3)
        if tracked is None:return None
        returned,back,_=cv2.calcOpticalFlowPyrLK(current,previous,tracked,None,winSize=(21,21),maxLevel=3)
        keep=status.ravel().astype(bool)&back.ravel().astype(bool)&(np.linalg.norm(returned[:,0]-points,axis=1)<1.5)
        if keep.sum()<8:return None
        result,inliers=cv2.findHomography(self.points[keep],tracked[keep,0],cv2.RANSAC,2.)
        if result is None or inliers.sum()<8:return None
        return result,dict(inliers=int(inliers.sum()),matches=int(keep.sum()),correlation=None)

def segment(image,options):
    """One object mask from a box prompt (options['box_xyxy']); the sam2 backend also takes optional 'positive' and
    'negative' click lists [[x,y],...] in image pixels, and then the box may be omitted if a positive click is given."""
    pos=[list(map(float,c)) for c in (options.get("positive") or [])];neg=[list(map(float,c)) for c in (options.get("negative") or [])]
    box=options.get("box_xyxy")
    if options["backend"]=="sam2":
        if box is None and not pos:raise ValueError("sam2 segment needs box_xyxy or at least one positive click")
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        model=build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml",str(ROOT/"checkpoints/sam2.1_hiera_tiny.pt"),device="cuda")
        predictor=SAM2ImagePredictor(model)
        clicks=pos+neg
        points=np.array(clicks,dtype=np.float32).reshape(-1,2) if clicks else None;labels=np.array([1]*len(pos)+[0]*len(neg),dtype=np.int32) if clicks else None
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            predictor.set_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            masks,scores,_=predictor.predict(point_coords=points,point_labels=labels,box=None if box is None else np.array(box,dtype=np.float32),multimask_output=True)
        mask=masks[int(np.argmax(scores))].astype(bool)
    elif options["backend"]=="sam3":
        if pos or neg:raise ValueError("click prompts are only supported by the sam2 backend")
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        checkpoint=ROOT/options.get("checkpoint","checkpoints/sam3.pt")
        if not checkpoint.is_file():raise FileNotFoundError(f"Missing local SAM3 checkpoint: {checkpoint}")
        model=build_sam3_image_model(device="cuda",compile=False,checkpoint_path=str(checkpoint),load_from_HF=False)
        predictor=Sam3Processor(model,device="cuda")
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            state=predictor.set_image(Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))
            x0,y0,x1,y1=options["box_xyxy"];h,w=image.shape[:2]
            state=predictor.add_geometric_prompt([(x0+x1)/(2*w),(y0+y1)/(2*h),(x1-x0)/w,(y1-y0)/h],True,state)
        if len(state["scores"])==0:raise RuntimeError("SAM3 found no mask for this box prompt")
        mask=state["masks"][int(state["scores"].argmax()),0].cpu().numpy().astype(bool)
    else:raise ValueError("Choose sam2 or sam3")
    del predictor,model;gc.collect();torch.cuda.empty_cache()
    return mask

def queries(image,mask,corners,object_corners,maximum):
    polygon=np.zeros(mask.shape,np.uint8);cv2.fillConvexPoly(polygon,np.rint(corners).astype(np.int32),255)
    allowed=((polygon>0)&mask).astype(np.uint8)*255
    allowed=cv2.erode(allowed,np.ones((3,3),np.uint8))
    keypoints=cv2.goodFeaturesToTrack(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),maxCorners=maximum-4,
        qualityLevel=.02,minDistance=3,mask=allowed)
    points=np.vstack((corners,keypoints.reshape(-1,2))) if keypoints is not None else corners.copy()
    H=cv2.getPerspectiveTransform(corners.astype(np.float32),object_corners[:,:2].astype(np.float32))
    local=cv2.perspectiveTransform(points[None].astype(np.float32),H)[0]
    return points,np.column_stack((local,np.zeros(len(local))))

def track(video,points,device,reference_index=0):
    model=torch.hub.load(str(ROOT/"external/co-tracker"),"cotracker3_offline",source="local").to(device).eval()
    tensor=torch.from_numpy(video).permute(0,3,1,2)[None].float().to(device)
    query=torch.tensor(np.column_stack((np.full(len(points),reference_index),points)),dtype=torch.float32,device=device)[None]
    with torch.inference_mode():tracks,visible=model(tensor,queries=query,backward_tracking=reference_index>0)
    xy=tracks[0].cpu().numpy();visibility=visible[0].cpu().numpy().astype(bool)
    del model,tensor;gc.collect();torch.cuda.empty_cache()
    return xy,visibility

def fit_pose(points,pixels,visible,camera,previous):
    keep=visible&np.isfinite(pixels).all(axis=1)
    if keep.sum()<6:return None
    obj=points[keep].astype(np.float64);img=pixels[keep].astype(np.float64)
    _,inliers=cv2.findHomography(obj[:,:2],img,cv2.RANSAC,3.0)
    if inliers is None or inliers.sum()<6:return None
    obj,img=obj[inliers.ravel()>0],img[inliers.ravel()>0]
    result=cv2.solvePnPGeneric(obj,img,camera["K"],None,flags=cv2.SOLVEPNP_IPPE)
    if not result[0]:return None
    choices=[]
    for rvec,tvec in zip(result[1],result[2]):
        rvec,tvec=cv2.solvePnPRefineLM(obj,img,camera["K"],None,rvec,tvec)
        rot=cv2.Rodrigues(rvec)[0]
        if np.any((obj@rot.T+tvec.ravel())[:,2]<=0):continue
        projected=cv2.projectPoints(obj,rvec,tvec,camera["K"],None)[0].reshape(-1,2)
        rms=float(np.sqrt(np.mean(np.sum((projected-img)**2,axis=1))))
        pose=np.eye(4);pose[:3,:3]=rot;pose[:3,3]=tvec.ravel();pose=camera["T_base_camera"]@pose
        angle=np.linalg.norm(Rotation.from_matrix(previous[:3,:3].T@pose[:3,:3]).as_rotvec())
        choices.append((rms,angle,pose,len(obj)))
    if not choices:return None
    minimum=min(x[0] for x in choices)
    return min((x for x in choices if x[0]<=minimum+.25),key=lambda x:x[1])
