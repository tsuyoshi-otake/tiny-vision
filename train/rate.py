from pair import *
def readmodel(key):
 if (D/(key+'.bin')).is_file():
  from packpair import recover
  return recover((D/(key+'.bin')).read_bytes())
 net=Pair().to(memory_format=torch.channels_last)
 net.load_state_dict(torch.load(D/(key+'.pth'),weights_only=True))
 net.qat=not bool((net.steps[0]==1).all())
 return net.eval()
def score(key):
 net=readmodel(key)
 for part in ['dev4','dev','dev5','bgdev6']:
  a=apply(net,part,flip=False)
  t=Path(os.getenv('META','/mnt/m10'))
  rows=[json.loads(l)for l in (t/(part+'-0.jsonl')).read_text().splitlines()]
  for i,r in enumerate(rows):
   z=a.get(i,np.empty((0,6),'f'))
   r['z']=z[z[:,4].argsort()[::-1][:350]].round(5).tolist()
  (D/(key+part+'.json')).write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':
 for k in sys.argv[1:]:
  t=time.time();score(k);print(k,time.time()-t,flush=True)
