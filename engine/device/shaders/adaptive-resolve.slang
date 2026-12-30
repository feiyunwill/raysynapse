// SPDX-License-Identifier: MIT
// Optional single-sample D3D12 resolve. All four textures are the ordinary resolve inputs
// and its unmodified history output. No change to temporal feedback or GI transport.
#include "display.slang"
#include "types.slang"
#include "constants.slang"

Texture2D<float4> radiance : register(t0);
Texture2D<float4> velocity : register(t1);
Texture2D<float4> prior : register(t2);
Texture2D<float4> current : register(t3);
RWStructuredBuffer<uint> ranks : register(u0);

float brightness(float3 linear) {
    float3 codes=round(255.*saturate(toFinishedDisplay(max(0.,linear*frame.ambientExposure.w),frame.finishTone)));
    return dot(codes,float3(.2126,.7152,.0722));
}

// Share the halo across 64 scoring lanes. Pad partial tiles with zero gradient.
groupshared float light[100], totals[64];
[numthreads(8,8,1)]
void scoreTiles(uint3 group:SV_GroupID,uint3 thread:SV_DispatchThreadID,uint id:SV_GroupIndex) {
    uint2 size=uint2(frame.reserved[2].zw);
    [loop] for(uint j=id;j<100u;j+=64u) {
        int2 p=clamp(int2(group.xy*8)+int2(j%10,j/10)-1,0,int2(size)-1);
        light[j]=brightness(current.Load(int3(p,0)).rgb);
    }
    GroupMemoryBarrierWithGroupSync();
    uint i=(id/8+1)*10+id%8+1;
    float y=light[i];
    float sum=abs(y-light[i-1])+abs(y-light[i+1])+abs(y-light[i-10])+abs(y-light[i+10]);
    totals[id]=all(thread.xy<size) ? sum : 0.;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint stride=32;stride>0;stride>>=1) {
        if(id<stride) totals[id]+=totals[id+stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if(id==0) ranks[group.y*((size.x+7)/8)+group.x]=min(255u,uint(totals[0]/256.));
}

// A descending histogram finds the top 2%. The second scan assigns each lane
// disjoint ranges for tiles above the cutoff and for the earliest ties.
groupshared uint hist[256], prefix[256],cut,needed;
[numthreads(256,1,1)]
void selectTiles(uint lane:SV_GroupIndex) {
    uint2 size=uint2(frame.reserved[2].zw);
    uint n=((size.x+7)/8)*((size.y+7)/8);
    uint k=n/50, lo=lane*n/256, hi=(lane+1)*n/256;
    hist[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    [loop] for(uint j=lane;j<n;j+=256)InterlockedAdd(hist[ranks[j]],1u);
    GroupMemoryBarrierWithGroupSync();
    uint same=hist[lane];
    [unroll] for(uint h=1;h<256;h*=2){
        uint add=lane+h<256?hist[min(255u,lane+h)]:0;
        GroupMemoryBarrierWithGroupSync();
        hist[lane]+=add;
        GroupMemoryBarrierWithGroupSync();
    }
    uint above=hist[lane]-same;
    if(above<k && hist[lane]>=k){cut=lane;needed=k-above;}
    GroupMemoryBarrierWithGroupSync();
    // One 16-bit count per category. The host limits the grid to 65535 tiles.
    // Contiguous strips make the cutoff deterministic even when all tiles tie.
    uint both=0;
    [loop] for(uint i=lo;i<hi;++i){
        uint key=ranks[i];
        both+=key>cut?1u:(key==cut?65536u:0u);
    }
    prefix[lane]=both;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint s=1;s<256;s*=2){
        uint add=lane>=s?prefix[max(lane,s)-s]:0;
        GroupMemoryBarrierWithGroupSync();
        prefix[lane]+=add;
        GroupMemoryBarrierWithGroupSync();
    }
    uint prior=prefix[lane]-both, gt=prior&65535u, eq=prior>>16;
    [loop] for(uint i=lo;i<hi;++i){
        uint key=ranks[i];
        if(key>cut)ranks[n+gt++]=i;
        else if(key==cut && eq<needed)ranks[n+k-needed+eq++]=i;
    }
}

// Revisit a current raster sample only on selected tiles. No ray query or additional shading.
// Limit the correction toward the prior unmodified luma at this pixel. Final quantization, sky
// correction and changing tile membership can still change consecutive displayed steps.
[numthreads(8,8,1)]
void sampleTiles(uint3 group:SV_GroupID,uint3 local:SV_GroupThreadID) {
    uint2 size=uint2(frame.reserved[2].zw), tiles=(size+7)/8;
    uint count=tiles.x*tiles.y;
    uint tile=ranks[count+group.x];
    uint2 pixel=uint2(tile%tiles.x,tile/tiles.x)*8+local.xy;
    if(any(pixel>=size)) return;
    uint address=count+count/50+group.x*64;
    // Unselected tiles retain their score in [0,255]. Each winner owns exactly 64 words.
    if(all(local.xy==0u)) ranks[tile]=address+256;
    uint slot=address+local.y*8+local.x;
    ranks[slot]=0;
    float2 uv=(float2(pixel)+.5)/float2(size)+frame.jitter.xy;
    int2 site=int2(floor(uv*frame.screen.xy));
    if(any(site<0) || any(site>=int2(frame.screen.xy))) return;
    float4 v=velocity.Load(int3(site,0));
    float4 old=prior.Load(int3(pixel,0)), now=current.Load(int3(pixel,0));
    if(v.z<=0. || v.w<=0. || old.w<=0. || now.w<=0.) return;
    if(abs(now.w-v.w)>max(.005,.015*min(now.w,v.w))) return;
    float fresh=brightness(radiance.Load(int3(site,0)).rgb/frame.reserved[1].w);
    float recent=brightness(now.rgb);
    float step=brightness(old.rgb*abs(frame.temporal.w))-recent;
    float shift=clamp(.25*(fresh-recent),-4.75,4.75);
    ranks[slot]=asuint(clamp(shift,min(0.,step),max(0.,step)));
}
