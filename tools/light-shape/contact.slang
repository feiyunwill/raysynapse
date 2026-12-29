// SPDX-License-Identifier: MIT
// Compare point contacts with the capture walk using the actual Slang kernels on the CPU.
RWStructuredBuffer<uint> lightSet : register(u0);
#define FIELD_ONLY 1
#ifndef SKY_WALK
#define HORIZON 1
#define AT_POINTS 1
#endif
#include "diffuse-grid.slang"
#ifdef CONTACT_QUERY
// Feed known driver results into the real validation/fallback code. No DXR required.
#define DIFFUSE_QUERY 1
#define FIELD_QUERY 1
#define RayQuery FakeQuery
static const uint diffuseScene=0u;
static const uint fieldIndices[3]={0u,1u,2u};
static const float4 fieldVertices[12]={
    float4(-2.,-2.,1.,0.),float4(0.),float4(0.),float4(0.),
    float4(2.,-2.,1.,0.),float4(0.),float4(0.),float4(0.),
    float4(-2.,2.,1.,0.),float4(0.),float4(0.),float4(0.)};
struct FakeQuery<let flags : uint> {
    void TraceRayInline(uint scene,uint options,uint mask,RayDesc ray) { lightSet[388]=options; }
    bool Proceed() { return false; }
    uint CommittedStatus() { return lightSet[384u]; }
    uint CommittedInstanceID() { return lightSet[385u]; }
    float CommittedRayT() { return asfloat(lightSet[386u]); }
    uint CommittedPrimitiveIndex() { return lightSet[387u]; }
};
#endif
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
#ifdef SKY_WALK
    // Broad sky, low support, the finer levels and the existing rim stay untouched.
    if(fieldAperture(.8,.3,.1,.8,8.,1.)!=0. || fieldAperture(.8,.3,.005,.4,8.,1.)!=0. ||
       fieldAperture(.8,.3,.005,.8,4.,1.)!=0. || fieldAperture(.8,.3,.005,.8,8.,1.)!=1.) ++failures;
    for(int k=0;k<=100;++k) {
        float tilt=float(k)*.01;
        if(fieldAperture(tilt,.25,.005,.8,8.,1.)*fieldSkyRim(tilt,.25,.8,8.,1.)!=0.) ++failures;
    }
    if(fieldApertureTransmission(1.,.5)!=.125 || fieldApertureTransmission(1.,fieldSkyCorner)!=1. ||
       fieldApertureTransmission(0.,0.)!=1.) ++failures;
    // The box starts at 5.5 m. An any-hit box keeps the old ray limit,
    // but an aperture ray needs the actual distance even on an early exit.
    float limit=10.;
    if(firstSurface(0u,miss,from,d,limit,false,2u,5.5)!=0u || limit!=5.5) ++failures;
    // Neither the box nor the first triangle (4 m) proves the full shadow.
    // The unfinished search must stay inconclusive.
    limit=10.;
    if(firstSurface(0u,miss,from,d,limit,false,5u,3.)!=miss-1u || limit!=4.) ++failures;
    // A partial walk with no hit leaves the original distance untouched.
    limit=10.;
    if(firstSurface(0u,miss,from,d,limit,false,1u,3.)!=miss-1u || limit!=10.) ++failures;
    limit=10.;
    if(firstSurface(0u,miss,from,d,limit,false,6u,3.)!=1u || limit!=3.) ++failures;
    // No hit in the flat part of the curve. Use the closest in either order.
    for(uint i=0u;i<2u;++i) {
        limit=10.;
        if(firstSurface(0u,miss,from,d,limit,false,9u,1.)!=2u || limit!=2.) ++failures;
        lightSet[top+16u+7u]=3u;
        lightSet[top+24u+7u]=2u;
    }
#elif defined(CONTACT_QUERY)
    lightSet[0]=4u;
    lightSet[10]=1u;
    uint at=gridShape(0u,2u);
    lightSet[at+24u]=0u;
    lightSet[at+25u]=1u;
    lightSet[at+27u]=3u;
    lightSet[at+44u]=asuint(.5); // Reject close back faces within 2m.
    lightSet[384]=COMMITTED_TRIANGLE_HIT;
    lightSet[385]=2u;
    float3 n;
    bool back;
    // Check an unambiguous exact triangle in the query path by returning a
    // distance unavailable to the software path. Test both near and far limits.
    for(uint i=0u;i<3u;++i) {
        float t=10.;
        float result=i==0u?2.25:(i==1u?1.5:10.);
        lightSet[386]=asuint(result);
        float expected=i==0u?2.25:2.;
        uint winner=fieldTrace(0u,from,d,t,n,back);
        if(winner!=2u || t!=expected || !back || n.z!=1.) ++failures;
        t=10.;
        winner=firstSurface(0u,miss,from,d,t);
        if(winner!=2u || t!=expected) ++failures;
    }
    lightSet[386]=asuint(2.25);
    for(uint issue=0u;issue<4u;++issue) {
        lightSet[385]=issue==0u?3u:2u;
        lightSet[387]=issue==1u?2u:0u;
        lightSet[at+27u]=issue==2u?2u:3u;
        lightSet[at+26u]=issue==3u?2u:0u;
        float t=10.;
        uint winner=fieldTrace(0u,from,d,t,n,back);
        if(winner!=2u || t!=(issue==3u?2.25:2.) || back!=(issue!=3u) || n.z!=(issue==3u?-1.:1.)) ++failures;
    }
    // The mirrored triangle faces the origin. Keep a close front hit even when
    // the same distance requires a retry for an unmirrored back hit.
    lightSet[at+26u]=1u;
    lightSet[386]=asuint(1.5);
    float t=10.;
    if(fieldTrace(0u,from,d,t,n,back)!=2u || t!=1.5 || back || n.z!=-1.) ++failures;
    // Visibility needs any blocker. Lamp attribution needs the nearest.
    lightSet[386]=asuint(2.25);
    if(reachesLight(0u,miss,from,d,10.) || (lightSet[388]&RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH)==0u) ++failures;
    t=10.;
    if(firstSurface(0u,miss,from,d,t)!=2u || t!=2.25 || lightSet[388]!=0u) ++failures;
    lightSet[384]=COMMITTED_NOTHING;
    t=10.;
    if(fieldTrace(0u,from,d,t,n,back)!=miss || t!=10.) ++failures;
#else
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
#endif
    lightSet[0]=failures;
}
