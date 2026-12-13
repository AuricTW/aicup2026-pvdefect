"""Exact frozen class-agnostic auxiliary masks and canonical pixel construction."""
import copy
import hashlib
from pathlib import Path

class Frontend:
    def __init__(self,project,cv2,np,torch,Image,YOLO):
        from input_contract import mask_functions,original_crop
        from scripts.rebuild_content_roi_core_v2 import content_box,points_to_original
        from pvdefect.geometry import points_for_export
        self.cv2,self.np,self.torch,self.Image=cv2,np,torch,Image
        self.original_crop=original_crop;self.functions=mask_functions()
        self.private_output=Path(__file__).resolve().parent/'auxiliary_predict'
        self.content_box=content_box;self.points_to_original=points_to_original;self.points_for_export=points_for_export
        weights=project/'runs/leaderboard_20261008_g4_irROI_eoControl_v1/Windows_received_direct_v1/roi/IR/fold_0/train/weights/last.pt'
        with weights.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()=='f3699002efdf9f5a0d5a03104d8c8fbe83d15b9e1be34944d9f085fbcf61735f'
        self.model=YOLO(str(weights));assert self.model.model.model[-1].nc==2
        assert all(bool(torch.isfinite(p).all()) for p in self.model.model.parameters())
    def frame(self,path,objects):
        cv2,np,torch,Image=self.cv2,self.np,self.torch,self.Image
        pixels=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
        assert pixels is not None
        # Official already-gray files can retain tiny channel differences; keep
        # their verified bytes, with the same PIL L conversion used in training.
        channel_spread=float((pixels.max(2).astype(np.int16)-pixels.min(2)).mean())
        cpu=torch.from_numpy(pixels.copy());assert torch.equal(cpu,cpu.to('cuda').cpu())
        h,w=pixels.shape[:2];crop=self.content_box(pixels);x0,y0,x1,y1=crop['box']
        result=self.model.predict(pixels[y0:y1,x0:x1].copy(),imgsz=960,batch=1,conf=.3,iou=.7,max_det=300,retina_masks=True,device=0,half=False,verbose=False,save=False,project=str(self.private_output),name='fixed',exist_ok=True)[0]
        assert torch.isfinite(result.boxes.data).all()
        pool=[];rejected=0
        if result.masks is not None:
            assert torch.isfinite(result.masks.data).all() and len(result.masks.xy)==len(result.boxes)
            for index,xy in enumerate(result.masks.xy):
                assert int(result.boxes.cls[index]) in [0,1]
                try:points=self.points_for_export(self.points_to_original(xy,crop['box'],w,h),w,h)
                except ValueError:rejected+=1;continue
                pool.append(dict(points=points,confidence=float(result.boxes.conf[index])))
        else:assert not len(result.boxes)
        dummy=[dict(o,label='hotspot') for o in copy.deepcopy(objects)]
        refined,_,associations=self.functions['refine'](dummy,pool)
        matched={entry['pred_index'] for entry in associations}
        with Image.open(path) as image:gray=np.asarray(image.convert('L')).copy()
        assert gray.shape==(h,w)
        patches=[];records=[]
        for index,obj in enumerate(objects):
            if index in matched:
                patch,transform=self.functions['rectify'](gray,refined[index]['points'],cv2,np,Image)
                points=refined[index]['points']
            else:
                patch=self.original_crop(Image.fromarray(gray),obj['points'],np,Image);transform=None;points=None
            patches.append(patch);records.append(dict(matched=index in matched,mask_points=points,transform=transform))
        return patches,records,dict(crop=crop,source_size=[w,h],verified_file_channel_spread=channel_spread,matched=len(matched),fallback=len(objects)-len(matched),rejected_masks=rejected)
