// SPDX-License-Identifier: MIT
// Compare point contacts with the capture walk using the actual Slang kernels on the CPU.
RWStructuredBuffer<uint> lightSet : register(u0);
#define FIELD_ONLY 1
#ifndef SKY_WALK
#define HORIZON 1
#define AT_POINTS 1
#else
#define POINT_SKY 1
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
    uint index;
    [mutating] void TraceRayInline(uint scene,uint options,uint mask,RayDesc ray) {
        lightSet[388]=options;
        index=0u;
    }
    [mutating] bool Proceed() {
        return (flags&RAY_FLAG_FORCE_NON_OPAQUE)!=0u && ++index<=lightSet[389u];
    }
    uint CandidateInstanceID() { return lightSet[390u+3u*index]; }
    uint CandidatePrimitiveIndex() { return lightSet[391u+3u*index]; }
    float CandidateTriangleRayT() { return asfloat(lightSet[392u+3u*index]); }
    float3x4 CandidateWorldToObject3x4() {
        // The triangle lies on local z=1. Model a small error in the reported t.
        float t=CandidateTriangleRayT();
        // A translation along the triangle can preserve t while the hit falls outside.
        float shift=t==2.25001?asfloat(lightSet[402]):0.;
        return float3x4(1.,0.,0.,shift,0.,1.,0.,0.,0.,0.,1.,1.-(t==2.25001?2.25:t));
    }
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
#ifdef CONTACT_QUERY
    // Include all corners, folded edges, and each tap of the 16 x 16 octahedral map.
    [loop] for(int row=-1;row<=16;++row) {
        [loop] for(int col=-1;col<=16;++col) {
            int2 c=int2(col,row);
            if(col<0 || col>15) {
                c.x=col<0?0:15;
                c.y=15-c.y;
            }
            if(c.y<0 || c.y>15) {
                c.y=c.y<0?0:15;
                c.x=15-c.x;
            }
            if(any(fieldTexel(int2(col,row))!=c)) ++failures;
        }
    }
#endif
    float3 from=float3(-.25,-.25,0.),d=float3(0.,0.,1.);
#ifdef SKY_WALK
    // Broad sky, low support, the finer levels and the existing rim stay untouched.
    if(fieldAperture(.8,.3,.1,.8,8.,1.)!=0. || fieldAperture(.8,.3,.005,.4,8.,1.)!=0. ||
       fieldAperture(.8,.3,.005,.8,4.,1.)!=0. || fieldAperture(.8,.3,.005,.8,8.,1.)!=1.) ++failures;
    for(int k=0;k<=100;++k) {
        float tilt=float(k)*.01;
        if(fieldAperture(tilt,.25,.005,.8,8.,1.)*fieldSkyRim(tilt,.25,.8,8.,1.)!=0.) ++failures;
    }
    // No support, one probe, then two equal probes at quarter sky.
    if(fieldSkyExcess(0.,0.,0.)!=0. || fieldSkyExcess(.0625,.125,.25)!=0. ||
       fieldSkyExcess(.25,.5,1.)!=0.) ++failures;
    // A quarter-open probe and a closed one, equally weighted. Both
    // the linear and squared-root blends scale with the level weight.
    if(fieldSkyExcess(.125,.25,1.)!=.0625 || fieldSkyExcess(.0625,.125,.5)!=.03125) ++failures;
    // A planar sample, a valley and a single edge preserve support.
    if(fieldRidgeSupport(0.,1.,float2(1.,1.))!=1. || fieldRidgeSupport(-1.,1.,float2(1.,1.))!=1. ||
       fieldRidgeSupport(1.,1.,float2(1.,0.))!=1. || fieldRidgeSupport(1.,1.,float2(0.,1.))!=1. ||
       fieldRidgeSupport(.25,1.,float2(.25,.25))!=.75 || fieldRidgeSupport(1.,4.,float2(1.,1.))!=.75 ||
       fieldRidgeSupport(1.,1.,float2(2.,2.))!=0.) ++failures;
    // One expected observation leaves exp(-1) through. A larger opening
    // supports stronger occlusion. No evidence must mean no shadow.
    float unit=1./864.;
    if(abs(fieldApertureTransmission(1.,.5,unit)-.36787944)>.00001 ||
       fieldApertureTransmission(1.,.5,0.)!=1. || fieldApertureTransmission(1.,fieldSkyCorner,unit)!=1. ||
       fieldApertureTransmission(0.,0.,unit)!=1.) ++failures;
    for(int k=0;k<32;++k) {
        float a=float(k)/4096.,b=float(k+1)/4096.;
        float strong=fieldApertureTransmission(1.,.5,b);
        float weak=fieldApertureTransmission(1.,.5,a);
        float fade=fieldApertureTransmission(1.,.5*(fieldSkyReach+fieldSkyCorner),b);
        if(!(strong>=0. && strong<=weak && weak<=1. && strong<=fade && fade<=1.)) ++failures;
    }
    // A hit on visit 192 keeps full weight. The last visit can
    // neither cast a new shadow nor erase one from an earlier hit.
    float start=fieldSkyCorner;
    float halfway=.5*(fieldSkyReach+fieldSkyCorner);
    if(!skyVisibility(1.,191u,.5,start) || start!=fieldSkyReach) ++failures;
    start=fieldSkyCorner;
    if(!skyVisibility(1.,223u,.5,start) || abs(start-halfway)>.00001) ++failures;
    if(!skyVisibility(1.,255u,.25,start) || abs(start-halfway)>.00001) ++failures;
    start=fieldSkyCorner;
    if(!skyVisibility(1.,255u,.25,start) || start!=fieldSkyCorner) ++failures;
    // A miss must leave the entire ray open. A confirmed triangle
    // can limit the light even before finding the closest surface.
    float3 unused;
    bool ignored;
    float partial=5.*fieldSkyCorner;
    if(pointTrace(0u,miss,from,d,partial,1u,false,false,unused,ignored,5.)!=miss-1u ||
       partial!=5.*fieldSkyCorner) ++failures;
    if(pointTrace(0u,miss,from,d,partial,5u,false,false,unused,ignored,5.)!=miss-1u ||
       partial!=4.) ++failures;
    if(pointTrace(0u,miss,from,d,partial,6u,false,false,unused,ignored,5.)!=1u ||
       partial!=5.*fieldSkyReach) ++failures;
    partial=8.*fieldSkyCorner;
    if(pointTrace(0u,miss,from,d,partial,2u,false,false,unused,ignored,8.)!=0u ||
       partial!=8.*fieldSkyReach) ++failures;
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
    // A close back face alone cannot shadow the camera. The unfiltered
    // software tree would report a hit at 2 m. Check a second candidate
    // at a different distance in each order and with ambiguous inputs.
    lightSet[386]=asuint(1.5);
    lightSet[389]=1u;
    lightSet[393]=2u;
    lightSet[395]=asuint(1.5);
    float segment=10.;
    if(fieldTrace(0u,from,d,segment,n,back)!=miss || segment!=10.) ++failures;
    uint other=gridShape(0u,1u);
    lightSet[other+25u]=1u;
    lightSet[other+27u]=3u;
    for(uint i=0u;i<10u;++i) {
        uint near=i==1u?396u:393u,far=i==1u?393u:396u;
        lightSet[389]=i==2u?3u:2u;
        lightSet[near]=2u;
        lightSet[near+1u]=0u;
        lightSet[near+2u]=asuint(i==3u?2.:1.5);
        lightSet[far]=i==4u?0u:(i==5u?3u:1u);
        lightSet[far+1u]=i==6u?1u:0u;
        lightSet[far+2u]=asuint(i==7u?10.:2.25001);
        lightSet[399]=1u;
        lightSet[401]=asuint(2.25);
        lightSet[402]=asuint(i==8u?4.:i==9u?-4.:0.);
        segment=10.;
        uint winner=fieldTrace(0u,from,d,segment,n,back);
        if(winner!=(i<2u?1u:2u) || segment!=(i<2u?2.25:2.) || !back || n.z!=1.) ++failures;
    }
    lightSet[389]=0u;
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
