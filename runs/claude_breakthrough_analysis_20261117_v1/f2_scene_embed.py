"""11/28 Private research F2: scene embedding of every test and train pair (EO and IR images) with ImageNet ResNet18
(cached torchvision weights, no download, no training). Feature = L2-normalised global-average-pooled layer4 of the
image resized to 320x256 (IR) / 448x252 (EO). Writes f2_embed.npz {names, split, mod, feat}. No labels used."""
import numpy as np, cv2, torch, torchvision
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
TR = P / 'data/official/9_16_train_set/train'; TE = P / 'data/official/9_30_release/9_30_test_set/test'
m = torchvision.models.resnet18(); m.load_state_dict(torch.load(Path.home() / '.cache/torch/hub/checkpoints/resnet18-f37072fd.pth'))
m.fc = torch.nn.Identity(); m = m.cuda().eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
items = []
for split, root in (('train', TR), ('test', TE)):
    for mod in ('EO', 'IR'):
        for f in sorted((root / mod / 'image').glob('*.jpg')): items.append((split, mod, f))
feats = []
with torch.no_grad():
    for i in range(0, len(items), 32):
        batch = []
        for split, mod, f in items[i:i + 32]:
            im = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (448, 252) if mod == 'EO' else (320, 256), interpolation=cv2.INTER_AREA)
            batch.append(torch.from_numpy(im).permute(2, 0, 1).float() / 255.0)
        sizes = set(b.shape for b in batch)
        out = []
        for s in sizes:
            idx = [t for t, b in enumerate(batch) if b.shape == s]
            x = (torch.stack([batch[t] for t in idx]).cuda() - mean) / std
            y = torch.nn.functional.normalize(m(x), dim=1).cpu().numpy()
            out += list(zip(idx, y))
        feats += [v for _, v in sorted(out, key=lambda t: t[0])]
np.savez(HERE / 'f2_embed.npz', names=np.array([f.stem for _, _, f in items]), split=np.array([s for s, _, _ in items]),
         mod=np.array([m_ for _, m_, _ in items]), feat=np.stack(feats).astype(np.float32))
print('done', len(items))
