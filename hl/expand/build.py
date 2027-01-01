"""Build the expanded HL search using the same integer features and decision trees."""
from pathlib import Path
import os,subprocess,tempfile,shutil
here=Path(__file__).resolve().parent
os.chdir(here)
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
with tempfile.TemporaryDirectory() as temp:
    p=Path(temp)/'wide'
    p.mkdir()
    for f in Path('../wide').glob('*.h'):shutil.copy(f,p)
    (p.parent/'round2').mkdir()
    shutil.copy('../round2/rules.h',p.parent/'round2')
    shutil.copy('shards.c',p)
    # Reuse the exact model extraction and threshold edits of the base package.
    build=Path('../hybrid/build.sh').read_text().split("<<'PY'\n")[1].split('\nPY\n')[0]
    subprocess.run(['python3','-B','-',str(p)],input=build.encode(),check=True)
    # Open a smaller scale, then restore the original scale schedule.
    cfg=p/'config.h'
    text=cfg.read_text()
    for name,old,new in [('FIRST',166,143),('GATE',191000,183000),('EARLY',-54,-70),
                         ('CUTOFF',-113000,-154000),('NMS',41,38)]:
        text=replace(text, f'#define {name} ({old})', f'#define {name} ({new})')
    cfg.write_text(text)
    s=(p/'hog.h').read_text()
    for name in ['byte gray','Hist hist','Pack votes']:
        s=replace(s,'LOCAL '+name,'static _Thread_local '+name)
    # Trim each independent stripe to the required rows. Include the 16-row
    # HOG window, one normalization neighbour and gradient interpolation.
    s=replace(s,'const byte *img,int width){',"""const byte *img,int width,int loRow,int hiRow){
    const int y0=hi(0,loRow-10), y1=lo(ny,hiRow+10);""")
    assert s.count('for(int y=0;y<h;y++)')==3
    s=s.replace('for(int y=0;y<h;y++)','for(int y=5*y0;y<lo(h,5*y1+3);y++)')
    s=replace(s,'for(int y=2;y<h-2;y++)','for(int y=5*y0+2;y<lo(h-2,5*y1+2);y++)')
    s=replace(s,'for(int y=0;y<=ny;y++)','for(int y=y0;y<=y1;y++)')
    s=replace(s,'for(int y=-PAD;y<ny+PAD;y++)','for(int y=loRow-8;y<hiRow+7;y++)')
    (p/'hog.h').write_text(s)
    s=replace((p/'pyramid.h').read_text(),'pitch==FIRST?FINE:', 'pitch==FIRST?166:pitch==166?FINE:')
    s=replace(s,'static void pyramid(const byte *image,int width,int height,const s8 *weights){',
              'static void integral(const byte *image,int width,int height){')
    s=replace(s,'    for(int pitch=FIRST;',"""}
static int split(int width,int height){
    nJobs=0;
    atomic_store_explicit(&nextJob,0,memory_order_relaxed);
    for(int pitch=FIRST;""")
    s=replace(s,'        channels(pitch,nx,ny,image,width);',"""        int stripes=lo(ny-9,pitch==FIRST?4:pitch==166?3:pitch<=255?2:1);
        for(int i=0;i<stripes;i++){
            if(nJobs==MAX_JOBS)return 0;
            jobs[nJobs++]=(Job){pitch,5+(ny-9)*i/stripes,5+(ny-9)*(i+1)/stripes};
        }
    }
    return 1;
}
static void pyramid(const byte *image,int width,int height,const s8 *weights,Job job){
    {
        int pitch=job.pitch,step=pitch*5,nx=(width<<8)/step,ny=(height<<8)/step;
        channels(pitch,nx,ny,image,width,job.row0,job.row1);""")
    s=replace(s,'for(int cy=5;cy<=ny-5;cy++)','for(int cy=job.row0;cy<job.row1;cy++)')
    (p/'pyramid.h').write_text(s)
    s=Path('../wide/detect.c').read_text().split('LOCAL byte frame[')[0]
    for name in ['Box proposals','int count;']:
        s=replace(s,'LOCAL '+name,'static _Thread_local '+name)
    (p/'stage.h').write_text(s)
    subprocess.run(['gcc','-O3','-fno-align-loops','-fno-align-jumps','-fno-align-functions','-mavx2','-fno-tree-vectorize','-fno-strict-aliasing',
                    '-pthread','-Wl,--build-id=none','-s','shards.c','-o','scout'],cwd=p,check=True)
    binary=(p/'scout').read_bytes()
    assert binary.count((p/'model.bin').read_bytes())==1
    Path('scout').write_bytes(binary)
    Path('scout').chmod(0o755)
