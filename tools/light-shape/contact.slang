// SPDX-License-Identifier: MIT
// Compare point contacts with the capture walk using the actual Slang kernels on the CPU.
RWStructuredBuffer<uint> lightSet : register(u0);
#define FIELD_ONLY 1
#define HORIZON 1
#define AT_POINTS 1
#include "diffuse-grid.slang"
#include "diffuse-rays.slang"

void put3(uint at,float3 value) {
    lightSet[at]=asuint(value.x);
    lightSet[at+1u]=asuint(value.y);
    lightSet[at+2u]=asuint(value.z);
}
void node(uint at,uint next,uint leaf) {
    put3(at,-8.);
    lightSet[at+3u]=next;
    put3(at+4u,8.);
    lightSet[at+7u]=leaf;
}
void shape(uint id,uint root,float z) {
    uint at=gridShape(0u,id);
    put3(at,float3(0.,0.,z));
    lightSet[at+30u]=id;
    lightSet[at+31u]=root;
    for(uint axis=0u;axis<3u;++axis) {
        uint address=at+32u+4u*axis;
        lightSet[address+axis]=asuint(1.);
        lightSet[address+3u]=asuint(.5);
    }
}
void tri(uint at,float z) {
    put3(at,float3(-2.,-2.,z));
    put3(at+3u,float3(4.,0.,0.));
    put3(at+6u,float3(0.,4.,0.));
}
[numthreads(1,1,1)]
void checkWalk() {
    uint top=512u,a=65536u,b=a+42u;
    lightSet[9]=top;
    lightSet[23]=320u;
    lightSet[347]=3u; // Draw 3 is posed.
    node(top,top+40u,0u);
    node(top+8u,top+16u,1u);  // Box
    node(top+16u,top+24u,2u); // Two triangles in separate leaves
    node(top+24u,top+32u,3u); // Another instance
    node(top+32u,top+40u,4u); // Posed box
    lightSet[4]=top+40u;
    shape(0u,1u,6.);
    shape(1u,a,2.);
    shape(2u,b,1.);
    shape(3u,1u,1.);
    node(a,b,0u);
    node(a+8u,a+25u,1u);
    tri(a+16u,2.);
    node(a+25u,b,1u);
    tri(a+33u,1.);
    node(b,b+17u,1u);
    tri(b+8u,1.);
    uint failures=0u;
    float3 from=float3(-.25,-.25,0.),d=float3(0.,0.,1.);
    // The top root and first leaf cost two visits. Early box hits keep the limit.
    float limit=10.;
    if(firstSurface(0u,miss,from,d,limit,true,2u)!=0u || limit!=10.) ++failures;
    limit=10.;
    if(firstSurface(0u,0u,from,d,limit,true,5u)!=1u || limit!=4.) ++failures;
    limit=10.;
    if(firstSurface(0u,miss,from,d,limit,false,5u)!=miss-1u || limit!=4.) ++failures;
    limit=10.;
    if(firstSurface(0u,miss,from,d,limit,false,9u)!=2u || limit!=2.) ++failures;
    // A reduced budget can leave a mesh incomplete. Preserve the last complete
    // normal and shape, even when the partial mesh has shortened the distance.
    float3 n;
    bool back;
    limit=10.;
    uint hit=pointTrace(0u,miss,from,d,limit,5u,true,false,n,back);
    if(hit!=0u || limit!=4. || n.z!=-1. || back) ++failures;
    // Check both sides of sheets, inside boxes, misses and interval cutoffs.
    for(uint flags=0u;flags<=2u;flags+=2u) {
        lightSet[gridShape(0u,2u)+26u]=flags;
        for(int i=-8;i<=8;++i) for(int j=0;j<=16;++j) for(int k=-1;k<=1;k+=2) {
            float3 p=float3(.375*float(i),-.25,.5*float(j)),v=float(k)*d;
            float t=10.,refT=t;
            float3 refN;
            bool refBack;
            uint offset;
            uint reference=fieldTrace(0u,p,v,refT,refN,refBack,offset);
            hit=fieldTrace(0u,p,v,t,n,back);
            if(hit!=reference || t!=refT || back!=refBack || any(n!=refN)) ++failures;
        }
    }
    // A missed parent skips its children, then the top walk must resume.
    lightSet[a]=asuint(1.);
    limit=10.;
    if(firstSurface(0u,0u,from,d,limit,true)!=2u || limit!=2.) ++failures;
    // Whole triangle leaf at exact budget, without a top sibling or open mesh.
    lightSet[4]=top+32u;
    limit=10.;
    if(firstSurface(0u,miss,from,d,limit,false,6u)!=2u || limit!=2.) ++failures;
    lightSet[0]=failures;
}
