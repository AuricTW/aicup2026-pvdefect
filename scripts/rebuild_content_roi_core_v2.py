"""Frozen image-only native content ROI; no annotations, learned values or resize."""
import math
import numpy as np

POLICY = dict(version='native_uniform_background_context_v2',background_color_tolerance=8,
              border_band_pixels=4,border_black_fraction_min=.98,
              minimum_content_extent=16,context_fraction=.10,minimum_context_pixels=16,
              maximum_crop_area_fraction=.80)

def content_box(image):
    a=np.asarray(image)
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<2:
        raise ValueError('Expected native uint8 three-channel pixels')
    h,w=a.shape[:2];band=min(POLICY['border_band_pixels'],max(1,min(w,h)//8))
    border=np.zeros((h,w),dtype=bool)
    border[:band]=True;border[-band:]=True;border[:,:band]=True;border[:,-band:]=True
    colors,counts=np.unique(a[border],axis=0,return_counts=True)
    background=colors[int(counts.argmax())]
    dark=np.abs(a.astype(np.int16)-background.astype(np.int16)).max(2)<=POLICY['background_color_tolerance']
    black=float(dark[border].mean());full=[0,0,w,h]
    result=dict(box=full,original_size=[w,h],border_background_fraction=black,background_color=background.tolist(),
                applied=False,reason='border_not_uniform_background',native_pixels_added=False)
    if black<POLICY['border_black_fraction_min']:return result
    yy,xx=np.nonzero(~dark)
    if not len(xx):result['reason']='no_nonblack_content';return result
    left,top,right,bottom=int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1
    if min(right-left,bottom-top)<POLICY['minimum_content_extent']:
        result['reason']='content_too_small';return result
    mx=max(POLICY['minimum_context_pixels'],math.ceil((right-left)*POLICY['context_fraction']))
    my=max(POLICY['minimum_context_pixels'],math.ceil((bottom-top)*POLICY['context_fraction']))
    crop=[max(0,left-mx),max(0,top-my),min(w,right+mx),min(h,bottom+my)]
    area=(crop[2]-crop[0])*(crop[3]-crop[1])/(w*h)
    result.update(nonblack_bbox=[left,top,right,bottom],crop_area_fraction=area)
    if area>POLICY['maximum_crop_area_fraction']:
        result['reason']='insufficient_padding';return result
    result.update(box=crop,applied=True,reason='image_only_content_plus_context')
    return result

def normalized_points_to_crop(points,width,height,box):
    a=np.asarray(points,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=2 or len(a)<3 or not np.isfinite(a).all():
        raise ValueError('Invalid polygon coordinates')
    x0,y0,x1,y1=box;cw,ch=x1-x0,y1-y0
    if not (0<=x0<x1<=width and 0<=y0<y1<=height):raise ValueError('Invalid crop')
    source=a*np.array([width,height]);translated=(source-np.array([x0,y0]))/np.array([cw,ch])
    if np.any(translated<-1e-9) or np.any(translated>1+1e-9):
        raise ValueError('Frozen image-only crop excludes an annotated polygon; stop, never expand from GT')
    restored=translated*np.array([cw,ch])+np.array([x0,y0])
    if not np.allclose(restored,source,atol=1e-9,rtol=0):raise ValueError('Coordinate roundtrip')
    return translated

def points_to_original(points,box,width,height):
    a=np.asarray(points,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=2 or len(a)<2 or not np.isfinite(a).all():
        raise ValueError('Invalid prediction coordinates')
    x0,y0,x1,y1=box
    if not (0<=x0<x1<=width and 0<=y0<y1<=height):raise ValueError('Invalid crop')
    return a+np.array([x0,y0])
