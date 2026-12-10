import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve,roc_auc_score,average_precision_score

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='camp_top1_cpu28_original');p.add_argument('--dataset',required=True,choices=['nq','hotpotqa','msmarco']);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--validate-only',action='store_true');a=p.parse_args()
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(4)
 arrays=[];rows=[];parts={};seen=set()
 for split in ['train','val','test']:
  path=Path(a.root)/a.dataset/split
  arr=np.load(path/'activations.npy',mmap_mode='r'); rr=[json.loads(l) for l in (path/'metadata.jsonl').read_text().splitlines() if l.strip()]
  assert arr.shape==(len(rr),28,1536) and arr.dtype==np.float16
  pairs={}
  for r in rr:
   assert r['dataset']==a.dataset and r['split']==split
   pairs.setdefault(str(r['pair_id']),[]).append(int(r['label']))
  assert all(sorted(v)==[0,1] for v in pairs.values());assert not seen.intersection(pairs);seen.update(pairs)
  parts[split]=np.arange(len(rows),len(rows)+len(rr));rows.extend(rr);arrays.append(arr)
 y=np.array([int(r['label']) for r in rows]);g=np.array([str(r['pair_id']) for r in rows]);base=parts['train'];i,j=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=a.seed).split(base,groups=g[base]));tr,su=base[i],base[j];va,te=parts['val'],parts['test'];parts=dict(train=tr,support=su,validation=va,test=te)
 for k,v in parts.items():
  assert set(y[v])=={0,1};print(k,len(v),np.bincount(y[v]),flush=True)
  for l,w in parts.items():
   if k!=l:assert not set(g[v])&set(g[w])
 assert sorted(np.concatenate(list(parts.values())).tolist())==list(range(len(rows)))
 print('Pair-level validation PASSED',flush=True)
 if a.validate_only:return
 A=np.concatenate(arrays);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 (out/'split.json').write_text(json.dumps({k:v.tolist() for k,v in parts.items()}));(out/'metadata.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));(out/'config.json').write_text(json.dumps(vars(a),indent=2))
 device='cuda' if torch.cuda.is_available() else 'cpu';assert device=='cuda','GPU required';print(device,flush=True)
 def report(name,v,t):
  assert np.isfinite(v).all() and np.isfinite(t).all()
  f,r,th=roc_curve(y[va],v,drop_intermediate=False);eligible=np.flatnonzero(f<=.05);threshold=th[eligible[np.argmax(r[eligible])]];pred=t>=threshold
  result=dict(roc_auc=roc_auc_score(y[te],t),auprc=average_precision_score(y[te],t),tpr=float(pred[y[te]==1].mean()),fpr=float(pred[y[te]==0].mean()),threshold=float(threshold) if np.isfinite(threshold) else None,threshold_is_infinite=bool(np.isinf(threshold)),validation_fpr=float((v[y[va]==0]>=threshold).mean()),validation_tpr=float((v[y[va]==1]>=threshold).mean()))
  (out/(name+'.json')).write_text(json.dumps(result,indent=2));np.savez(out/(name+'_scores.npz'),validation=v,test=t,validation_labels=y[va],test_labels=y[te]);print(name,result,flush=True)
 L=A.shape[1];X=np.concatenate([A[:,L//2,:].astype('float32'),A[:,-1,:].astype('float32'),A.mean(axis=1).astype('float32')],axis=1);assert np.isfinite(X).all();sc=StandardScaler().fit(X[tr]);X=torch.tensor(np.clip(sc.transform(X),-8,8),device=device);Y=torch.tensor(y,dtype=torch.float32,device=device)
 model=nn.Sequential(nn.Linear(X.shape[1],256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,1)).to(device);opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.02)
 for epoch in range(100):
  model.train()
  for b in torch.tensor(tr,device=device)[torch.randperm(len(tr),device=device)].split(32):
   opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(model(X[b]).squeeze(-1),Y[b]);loss.backward();opt.step()
 model.eval()
 with torch.no_grad():report('camp',torch.sigmoid(model(X[va])).flatten().cpu().numpy(),torch.sigmoid(model(X[te])).flatten().cpu().numpy())
 del model,opt,X,Y
 from torchvision.models import resnet18
 subset=np.asarray(A[tr],dtype=np.float32);mu=float(subset.mean());sigma=float(subset.std()+1e-6);del subset
 def tensor(i):return torch.from_numpy((np.asarray(A[int(i)],dtype=np.float32)-mu)/sigma).unsqueeze(0)
 class Triplets(Dataset):
  def __init__(self):self.rng=np.random.default_rng(a.seed);self.by=[tr[y[tr]==k] for k in (0,1)]
  def __len__(self):return len(tr)*4
  def __getitem__(self,i):
   k=int(self.rng.integers(2));u,v=self.rng.choice(self.by[k],2,replace=False);w=self.rng.choice(self.by[1-k]);return tensor(u),tensor(v),tensor(w)
 net=resnet18(weights=None);net.conv1=nn.Conv2d(1,64,(3,7),(1,2),(1,3),bias=False);net.fc=nn.Linear(net.fc.in_features,128);net=net.to(device)
 def encode(x):return nn.functional.normalize(net(x),p=2,dim=-1)
 opt=torch.optim.Adam(net.parameters(),lr=1e-4);lossfn=nn.TripletMarginLoss(margin=1.);dl=DataLoader(Triplets(),batch_size=16,shuffle=True,num_workers=0);best=float('inf');state=None;patience=5
 for epoch in range(30):
  net.train();losses=[]
  for u,v,w in dl:
   opt.zero_grad();loss=lossfn(encode(u.to(device)),encode(v.to(device)),encode(w.to(device)));loss.backward();opt.step();losses.append(loss.item())
  avg=float(np.mean(losses));assert np.isfinite(avg);print('RevPRAG epoch',epoch+1,avg,flush=True)
  if avg<best-1e-4:best=avg;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};patience=5
  else:
   patience-=1
   if not patience:break
 net.load_state_dict(state);net.eval()
 @torch.no_grad()
 def embed(idx):return np.concatenate([encode(torch.stack([tensor(i) for i in b]).to(device)).cpu().numpy() for b in np.array_split(idx,max(1,int(np.ceil(len(idx)/32))))])
 support=embed(su)
 def score(idx):
  z=embed(idx);d=np.sqrt(((z[:,None,:]-support[None,:,:])**2).sum(-1));return d[:,y[su]==0].min(1)-d[:,y[su]==1].min(1)
 report('revprag',score(va),score(te))
if __name__=='__main__':main()
