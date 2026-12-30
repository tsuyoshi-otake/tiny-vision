from renderer import *
def run(k):
 key,j,n=k
 r=get(key)[j::n]
 prf=str(out/f'{key}-{j}')
 if Path(prf+'.done').exists():return
 read=[json.loads(v)for v in Path(prf+'.jsonl').read_text().strip().splitlines()] if Path(prf+'.jsonl').exists()else []
 tar=np.memmap(prf+'.raw','f','r+' if read else 'w+',shape=(len(r),350,18))
 assert all(u['id']==r[i]['id']for i,u in enumerate(read))
 print(key,j,'start',len(read),len(r),flush=True)
 with open(prf+'.jsonl','a')as meta:
  for i in range(len(read),len(r)):
   row=r[i];raw,ix,gs=runone(row,base)
   tar[i,:len(raw)]=raw
   meta.write(json.dumps(dict(row,count=len(raw)),separators=(',',':'))+'\n')
   if not i%100:meta.flush();print(key,j,i,flush=True)
 tar.flush();Path(prf+'.done').touch()
if __name__=='__main__':
 args=[(v.split(':')[0],j,int(v.split(':')[1]))for v in sys.argv[1:]for j in range(int(v.split(':')[1]))]
 with mp.get_context('fork').Pool(int(os.getenv('PROCS','2')))as pool:
  for _ in pool.imap_unordered(run,args):pass
