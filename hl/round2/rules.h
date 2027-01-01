// Each branch stores a seed and a signed threshold. Terminal values are integers.
typedef struct __attribute__((packed)) { unsigned short seed; s8 cut; } Test;
typedef struct __attribute__((packed)) { Test node[3]; s8 value[4]; } Tree;
static inline void attributes(const Meta *m,int *v){
    Box b=m->b;
    // All 4 part scores are needed for the two joint tests.
    for(int j=0;j<4;j++)v[j]=(m->part[j]>>10)-(j<2?64:0);
#if defined(TRAIN) || (USED & (1<<4))
    v[4]=(m->raw>>10)-160;
#endif
#if defined(TRAIN) || (USED & (1<<5))
    v[5]=(b.score>>10)-192;
#endif
#if defined(TRAIN) || (USED & (1<<6))
    v[6]=b.h>>2;
#endif
#if defined(TRAIN) || (USED & (1<<7))
    v[7]=(b.h*128)/m->height;
#endif
#if defined(TRAIN) || (USED & (1<<8))
    v[8]=(2*b.y+b.h)*64/m->height;
#endif
#if defined(TRAIN) || (USED & (1<<9))
    v[9]=ab(2*b.x+b.w-m->width)*128/m->width;
#endif
    v[10]=v[0]+v[1];
    v[11]=v[2]+v[3];
}
// Average a 2x2 cell patch before comparing its color or gradient.
static inline int region(const byte *p,int stride){
    return (p[0]+p[16]+p[stride]+p[stride+16])>>2;
}
static inline int test_value(unsigned id,const int *v,const byte *p,int stride){
    if(id<12)return v[id];
    // The product deliberately wraps modulo 2^32. Two sample locations
    // and a feature channel are regenerated from the same stored seed.
    unsigned u=id*2654435769u;
    int k=(u>>16)&15;
#ifdef SINGLE_CELL
    int a=p[(u>>28)*stride+((u>>21)&112)+k];
    int b=p[((u>>10)&15)*stride+((u>>2)&112)+k];
#else
    int a=region(p+((u>>28)&14)*stride+((u>>21)&96)+k,stride);
    int b=region(p+((u>>10)&14)*stride+((u>>2)&96)+k,stride);
#endif
    if(u&1)return ab(a-b);
    return (u&2)?a-b:a;
}
static inline int leaf(const Tree *t,const int *v,const byte *p,int stride){
    int at=0;
    for(int j=0;j<2;j++){
        Test node=t->node[at];
        at=at*2+1+(test_value(node.seed,v,p,stride)>node.cut);
    }
    return t->value[at-3];
}
