from packpair import *
name=sys.argv[1]
net=recover((D/(name+'.bin')).read_bytes())
rows=np.random.default_rng(7).integers(0,255,size=(2,26,23,15),dtype='u1')
rows.tofile(D/'demo.in')
with torch.no_grad():
 z,f=net(torch.from_numpy(rows),True)
 f2=torch.cat([.5*(f[...,0:8]+f[...,8:]),.5*(f[...,0:4]-f[...,8:12]).abs()],dim=-1)
 torch.cat([z,f2],dim=-1).numpy().astype('f').tofile(D/'demo.out')
