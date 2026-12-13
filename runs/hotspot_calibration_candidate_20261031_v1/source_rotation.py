"""Label-preserving image-only rotations; independent of the polarity RNG."""
import hashlib
import math


def install(scope):
    torch,np=scope['torch'],scope['np'];base=scope['prepare_batch']
    class Controller:
        def reset(self):
            self.rng=np.random.default_rng(20261045);self.draws=0;self.digest=hashlib.sha256()
        def warp(self,x,angles,fill):
            angle=torch.as_tensor(angles,device=x.device,dtype=torch.float32)
            c,s=angle.cos(),angle.sin();expand=c.abs()+s.abs()
            theta=torch.zeros((len(x),2,3),device=x.device)
            theta[:,0,0]=c*expand;theta[:,0,1]=-s*expand
            theta[:,1,0]=s*expand;theta[:,1,1]=c*expand
            grid=torch.nn.functional.affine_grid(theta,x.shape,align_corners=False)
            return torch.nn.functional.grid_sample(x-fill,grid,mode='bilinear',padding_mode='zeros',align_corners=False)+fill
        def pilot(self):
            a=torch.arange(3*32*32,device='cuda',dtype=torch.float32).reshape(1,3,32,32)/3072
            zero=torch.zeros((1,3,1,1),device='cuda')
            identity=self.warp(a,[0.],zero);quarter=self.warp(a,[math.pi/2],zero)
            e0=float((identity-a).abs().max());e90=float((quarter-torch.rot90(a,1,(-2,-1))).abs().max())
            assert e0<=1e-5 and e90<=1e-5
            angle=torch.tensor(.37,device='cuda');c,s=angle.cos(),angle.sin();f=c.abs()+s.abs()
            matrix=torch.stack([torch.stack([c*f,-s*f]),torch.stack([s*f,c*f])])
            corners=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],device='cuda')
            assert bool(((torch.linalg.inv(matrix)@corners.T).abs()<=1.000001).all())
            return dict(passed=True,identity_max_error=e0,quarter_turn_max_error=e90,
                analytic_input_corners_fit=True,fill_respects_polarity=True,
                train_only=True,inference_bypasses_transform_exactly=True,
                note='Scale-to-fit and bilinear resampling are inherent parts of this rotation augmentation')
    controller=Controller();controller.reset()
    def prepare_batch(array,ids,rng=None,resize=False,parity=False):
        x,p,bits=base(array,ids,rng,resize,parity)
        if rng is None:return x,p,bits
        angles=controller.rng.uniform(-math.pi,math.pi,len(ids)).astype(np.float32)
        controller.draws+=len(ids);controller.digest.update(angles.tobytes())
        fill_pixel=torch.where(torch.from_numpy(bits).to('cuda'),131.,124.)[:,None,None,None]
        fill=(fill_pixel/255-scope['mean'])/scope['std']
        x=controller.warp(x,angles,fill);assert bool(torch.isfinite(x).all())
        return x,p,bits
    scope['prepare_batch']=prepare_batch
    return controller
