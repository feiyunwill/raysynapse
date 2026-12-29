// SPDX-License-Identifier: MIT
// Rays through the triangle trees of diffuse-grid.slang, for the capture passes and the
// traced occlusion pass.
#ifdef DIFFUSE_CAPTURE
#define GRID diffuseData
#else
#define GRID lightSet
#endif
static const uint miss=fieldMiss;
// The tree of an animated mesh holds its rest pose. Seen from its own surface that is wrong.
#ifdef FIELD_ONLY
#define POSED(at) (GRID[(at)+30u]>=GRID[GRID[base+23u]+27u])
// These rays start on what the camera sees. A simpler version of that mesh can lie a little in front of it.
// Then the ray starts inside and must get out: back faces do not count this far.
#define LEAVE(at) (4.*asfloat(GRID[(at)+44u]))
#else
#define LEAVE(at) 0.
#define POSED(at) false
#endif
// Intersect a world or mesh-local ray without normalizing its transformed
// direction. Segment ends and the closest hit stay in world metres.
float3 inverseDirection(float3 d) {
    return 1./select(abs(d)<1.e-12,float3(1.e-12),d);
}
bool interval(float3 p,float3 inv,float3 lo,float3 hi,float limit,out float nearHit) {
    float3 a=(lo-p)*inv,b=(hi-p)*inv;
    float3 start=min(a,b),end=max(a,b);
    nearHit=max(start.x,max(start.y,start.z));
    return nearHit<limit && min(end.x,min(end.y,end.z))>=max(.0001,nearHit);
}
bool intersectsNode(uint node,float3 p,float3 inv,float limit) {
    float start;
    return interval(p,inv,gridRGB(node)-.00001,gridRGB(node+4u)+.00001,limit,start);
}
bool triangleHit(uint at,float3 o,float3 d,float leave,inout float distance) {
    float3 a=gridRGB(at),u=gridRGB(at+3u),v=gridRGB(at+6u);
    float3 h=cross(d,v),s=o-a,q=cross(s,u);
    float det=dot(u,h);
    if(abs(det)<1.e-12) return false;
    float3 t=float3(dot(s,h),dot(d,q),dot(v,q))/det;
    if(min(t.x,t.y)< -1.e-6 || t.x+t.y>1.000001 || !(t.z>.0001 && t.z<distance)) return false;
#ifdef FIELD_ONLY
    if(det<0. && t.z<leave) return false;
#endif
    distance=t.z;
    return true;
}
// All addresses in the triangle page exceed the reserved miss values.
uint meshIntersection(uint root,float3 o,float3 v,float leave,inout float distance,inout uint visits,uint budget,bool anyHit=false) {
    float3 inv=inverseDirection(v);
    uint closest=0u;
    uint node=root,stop=GRID[root+3u];
    [loop] while(node<stop && visits<budget) {
        ++visits;
        uint skip=GRID[node+3u],triangles=GRID[node+7u];
        bool test=intersectsNode(node,o,inv,distance);
        uint first=node+8u;
        node=test && triangles==0u?first:skip;
        if(test) {
            [loop] for(uint j=0u;j<triangles;++j)
                if(triangleHit(first+9u*j,o,v,leave,distance)) {
                    closest=first+9u*j;
                    if(anyHit) return closest;
                }
        }
    }
    return node<stop?65534u:closest;
}

// A light point can stop sooner. On exhaustion return the reserved
// incomplete result even if the walk has found a hit so far.
uint firstSurface(uint base,uint self,float3 p,float3 d,inout float distance,bool anyHit=false,uint cap=1024u) {
    if(!(distance>.0001)) return miss;
#ifdef DIFFUSE_QUERY
    RayDesc ray={p,.0001,d,distance};
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(diffuseScene,0,1,ray);
    while(q.Proceed()) {}
    if(q.CommittedStatus()==COMMITTED_TRIANGLE_HIT) {
        distance=q.CommittedRayT();
        return gridSlot(base,q.CommittedInstanceID());
    }
    return miss;
#else
    uint hit=miss;
    float3 worldInv=inverseDirection(d);
    uint top=GRID[base+9u],end=GRID[base+4u];
    uint visits=0u;
    uint budget=min(cap,(GRID[base+10u]&4u)!=0u?1024u:256u);
    [loop] while(top<end && visits<budget) {
        ++visits;
        uint next=GRID[top+3u],leaf=GRID[top+7u];
        bool overlap=intersectsNode(top,p,worldInv,distance);
        top=overlap?top+8u:next;
        if(!overlap || leaf==0u) continue;
        uint id=leaf-1u,at=gridShape(base,id),root=GRID[at+31u];
        if((id==self && root==1u) || POSED(at)) continue;
        SurfaceBound b=gridBound(at+28u);
        float3 o=b.local(p-gridRGB(at)),v=b.local(d),inv=inverseDirection(v);
        float t;
        if(root==1u) {
            if(interval(o,inv,-b.radii(),b.radii(),distance,t)) {
                if(anyHit) return id;
                distance=max(t,0.);
                hit=id;
            }
            continue;
        }
        uint triangle=meshIntersection(root,o,v,LEAVE(at),distance,visits,budget,anyHit);
        if(triangle==65534u) return 65534u;
        if(triangle!=0u) {
            if(anyHit) return id;
            hit=id;
        }
    }
    return top<end?65534u:hit;
#endif
}
// Only for yes/no occlusion. Exhausting either visit budget counts as blocked.
// Keep the nearest hit for emitter identity, depth, normals and probe relocation.
bool reachesLight(uint base,uint self,float3 p,float3 d,float distance) {
    float limit=distance;
    return firstSurface(base,self,p,d,limit,true)==miss;
}
// Test just one selected instance. The software tree and inline queries use the same
// analytic exit for a closed box and the same winding and inverse transpose for triangles.
bool fieldInstance(uint base,uint id,float3 p,float3 d,inout float distance,inout uint visits,
                   inout float3 normal,inout bool back,inout uint hit,inout uint offset) {
    uint at=gridShape(base,id),root=GRID[at+31u];
    if(POSED(at)) return true;
#ifdef FIELD_QUERY
    if(root==2u) return false; // No triangles in the software tree for this draw.
#endif
    SurfaceBound b=gridBound(at+28u);
    float3 o=b.local(p-gridRGB(at)),v=b.local(d),inv=inverseDirection(v);
    if(root==1u) {
        float t;
        if(interval(o,inv,-b.radii(),b.radii(),distance,t)) {
            float3 lo=(-b.radii()-o)*inv,hi=(b.radii()-o)*inv,entry=min(lo,hi),leave=max(lo,hi);
            bool within=t<-.001;
            float gone=min(leave.x,min(leave.y,leave.z));
            if(within && gone>=distance) return true;
            distance=within?gone:max(t,0.);
            hit=id;
            offset=2u;
            back=within;
            uint k=within?(leave.x<=min(leave.y,leave.z)?0u:(leave.y<=leave.z?1u:2u)):
                          (entry.x>=max(entry.y,entry.z)?0u:(entry.y>=entry.z?1u:2u));
            float3 local=0.;
            local[k]=(v[k]>0.)==within?1.:-1.;
            normal=normalize(b.world(local));
        }
        return true;
    }
    uint tri=meshIntersection(root,o,v,LEAVE(at),distance,visits,1024u);
    if(tri==65534u) return false;
    if(tri!=0u) {
        hit=id;
        offset=tri-root;
        normal=normalize(b.world(cross(gridRGB(tri+3u),gridRGB(tri+6u))));
        back=fieldBack(GRID[at+26u],d,normal);
    }
    return true;
}
// A back hit starts inside a box or meets a one-sided triangle from behind.
// On a two-sided triangle the normal faces the ray origin.
uint fieldTrace(uint base,float3 p,float3 d,inout float distance,out float3 normal,out bool back,out uint offset) {
    offset=0u;
    normal=-d;
    back=false;
    uint hit=miss,visits=0u;
#ifdef FIELD_QUERY
    if(!(distance>.0001)) return miss;
    uint winner,primitiveId;
    float limit;
    {
        RayDesc ray={p,.0001,d,distance};
        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(diffuseScene,0,1,ray);
        while(q.Proceed()) {}
        if(q.CommittedStatus()!=COMMITTED_TRIANGLE_HIT) return miss;
        winner=gridSlot(base,q.CommittedInstanceID());
        primitiveId=q.CommittedPrimitiveIndex();
        limit=q.CommittedRayT();
    }
    if(winner<miss-1u) {
        uint at=gridShape(base,winner),root=GRID[at+31u];
        if(root==1u) {
            // Closed boxes have analytic entry and exit, independent of source winding.
            float guard=max(.0001,limit*.00001);
            float exact=min(distance,limit+guard);
            if(fieldInstance(base,winner,p,d,exact,visits,normal,back,hit,offset) &&
               hit!=miss && abs(exact-limit)<=guard) {
                distance=exact;
                return hit;
            }
            hit=miss;
            normal=-d;
            back=false;
        } else if(root>2u && primitiveId<GRID[at+25u]) {
            // Primitive IDs are local to the original draw, before the software tree's sort.
            uint first=GRID[at+24u]+3u*primitiveId;
            uint3 index=uint3(fieldIndices[first],fieldIndices[first+1u],fieldIndices[first+2u]);
            if(all(index<GRID[at+27u])) {
                float3 a=fieldVertices[4u*index.x].xyz;
                float3 u=fieldVertices[4u*index.y].xyz-a;
                float3 v=fieldVertices[4u*index.z].xyz-a;
                // Match diffuseCorners on mirrored draws, then apply the inverse transpose.
                float3 face=gridBound(at+28u).world(cross(u,v));
                if((GRID[at+26u]&1u)!=0u) face=-face;
                float area=dot(face,face);
                if(area>0. && isfinite(area)) {
                    normal=face*rsqrt(area);
                    back=fieldBack(GRID[at+26u],d,normal);
                    distance=limit;
                    return winner;
                }
            }
        }
    }
    // Retry ambiguous hits with the ordinary software traversal and its visit limit.
    visits=offset=0u;
#endif
    float3 worldInv=inverseDirection(d);
    uint top=GRID[base+9u],end=GRID[base+4u];
    [loop] while(top<end && visits<1024u) {
        ++visits;
        uint next=GRID[top+3u],leaf=GRID[top+7u];
        bool overlap=intersectsNode(top,p,worldInv,distance);
        top=overlap?top+8u:next;
        if(!overlap || leaf==0u) continue;
        if(!fieldInstance(base,leaf-1u,p,d,distance,visits,normal,back,hit,offset)) {
            offset=1u;
            break;
        }
    }
    offset=fieldHitOffset(hit,offset,top<end);
    return hit;
}
uint fieldTrace(uint base,float3 p,float3 d,inout float distance,out float3 normal,out bool back) {
    uint ignored;
    return fieldTrace(base,p,d,distance,normal,back,ignored);
}
#if defined(DIFFUSE_FIELD) && !defined(FIELD_QUERY)
// The tree and ray are identical across the passes of this draw. Recompute
// the exact intersection instead of using the rounded visibility plane.
bool fieldRepeat(uint base,uint record,float3 p,float3 d,inout float distance,out float3 n,out bool back,out uint id) {
    uint offset=fieldHitWord(record);
    n=-d;
    back=false;
    id=miss;
    if(offset==0u) return true;
    if(offset==1u) return false;
    uint shape=fieldHitShape(record);
    if(shape>=GRID[base]) return false;
    uint at=gridShape(base,shape),root=GRID[at+31u];
    if(offset==2u) {
        uint visits=0u,unused=0u;
        fieldInstance(base,shape,p,d,distance,visits,n,back,id,unused);
        return id!=miss;
    }
    if(root<=2u || offset<8u) return false;
    if(root+offset+9u>GRID[root+3u]) return false;
    uint tri=root+offset;
    SurfaceBound b=gridBound(at+28u);
    if(!triangleHit(tri,b.local(p-gridRGB(at)),b.local(d),0.,distance)) return false;
    id=shape;
    n=normalize(b.world(cross(gridRGB(tri+3u),gridRGB(tri+6u))));
    back=fieldBack(GRID[at+26u],d,n);
    return true;
}
#endif
#undef GRID
#undef POSED
#undef LEAVE
