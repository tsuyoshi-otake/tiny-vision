// Pool of persistent workers. Process expensive pitches in horizontal stripes.
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdatomic.h>
typedef struct { int pitch,row0,row1; } Job;
enum { MAX_JOBS=48 };
static Job jobs[MAX_JOBS];
static int nJobs;
static atomic_uint nextJob;
#include "stage.h"
enum { LANES=8 };
static pthread_barrier_t gate;
static Output partial[MAX_JOBS];
static byte frame[4*M*M];
static unsigned width,height;

static void process(void){
 for(;;){
  unsigned i=atomic_fetch_add_explicit(&nextJob,1,memory_order_relaxed);
  if(i>=nJobs)break;
  count=0;
  pyramid(frame,width,height,trained,jobs[i]);
  partial[i].count=count;
  memcpy(partial[i].b,proposals,count*sizeof(Box));
 }
}
static void* worker(void *arg){
 for(;;){
  pthread_barrier_wait(&gate);
  if(!width)break;
  process();
  pthread_barrier_wait(&gate);
 }
 return NULL;
}
int main(void){
 expand();
 pthread_t threads[LANES-1];
 pthread_attr_t attr;
 if(pthread_attr_init(&attr)||pthread_attr_setstacksize(&attr,16*1024*1024)||
    pthread_barrier_init(&gate,NULL,LANES))return 3;
 for(uintptr_t i=1;i<LANES;i++)
  if(pthread_create(threads+i-1,&attr,worker,(void*)i))return 3;
 pthread_attr_destroy(&attr);
 for(;;){
  unsigned header[2];
  size_t n=fread(header,1,8,stdin);
  if(!n&&feof(stdin))break;
  if(n!=8||header[0]-1>=M||header[1]-1>=M)return 2;
  width=header[0];height=header[1];
  if(fread(frame,4,width*height,stdin)!=width*height)return 2;
  if(!split(width,height))return 2;
  integral(frame,width,height);
  pthread_barrier_wait(&gate);
  process();
  pthread_barrier_wait(&gate);
  // Merge stripes by pitch, then by row, preserving all score ties.
  // A window below rank 256 in its own range cannot enter the global top
  // 256. Insert ranges in scale order, retaining the original tie order.
  count=out.count=0;
  for(int lane=0;lane<nJobs;lane++)
   for(int j=0;j<partial[lane].count;j++)propose(partial[lane].b[j]);
  suppress();
  if(fwrite(&out,4+out.count*sizeof(Box),1,stdout)!=1||fflush(stdout))return 2;
 }
 width=0;
 pthread_barrier_wait(&gate);
 for(int i=0;i<LANES-1;i++)pthread_join(threads[i],NULL);
 pthread_barrier_destroy(&gate);
 return 0;
}
