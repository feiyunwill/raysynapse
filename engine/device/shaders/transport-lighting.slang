#if defined(SHADOW_PAGES) && defined(CENTER_PAGES) && !defined(LOBES)
#define SUN_AT_SAMPLES 1
// Where the plane of a triangle lies under the middle of the samples that it covers, for a pixel with four. The centre of
// the pixel can lie beyond the edge of the triangle, under or over the ground that is there.
float3 coveredPosition(uint covered,float2 pixel,float3 position,float3 plane) {
    // Both backends place four samples alike.
    static const float2 places[4]={float2(-.125,-.375),float2(.375,-.125),float2(-.375,.125),float2(.125,.375)};
    float2 middle=0.;
    float many=0.;
    [unroll] for(uint k=0u;k<4u;++k) {
        float seen=float((covered>>k)&1u);
        middle+=seen*places[k];
        many+=seen;
    }
    middle/=max(many,1.);
    float3 right=float3(frame.vp.x.x,frame.vp.y.x,frame.vp.z.x),up=float3(frame.vp.x.y,frame.vp.y.y,frame.vp.z.y);
    float3 from,ray;
    [branch] if(parallelProjection()) {
        float2 step=middle*float2(2,-2)*frame.screen.zw;
        from=position+right*(step.x/dot(right,right))+up*(step.y/dot(up,up));
        ray=cameraZ();
    } else {
        float2 ndc=(pixel+middle-.5*frame.screen.xy)*(float2(2,-2)*frame.screen.zw);
        float3 w=float3(frame.vp.x.w,frame.vp.y.w,frame.vp.z.w);
        from=frame.eyeTime.xyz;
        ray=cross(right-ndc.x*w,up-ndc.y*w);
    }
    float3 moved=from+ray*(dot(plane,position-from)/dot(plane,ray));
    // A plane seen from its edge has no such place close by.
    float3 far=position-frame.eyeTime.xyz,shift=moved-position;
    return dot(shift,shift)<.01*dot(far,far)?moved:position;
}
#endif

#ifdef DIFFUSE_GRID
// Return the source actually chosen. Sky history can use an estimate from
// a light point, including a backed blend, but never from a probe search.
[ForceInline]
bool cameraField(__ref FieldLight field,bool useField,__constref PointView pointView,
                 __constref Instance a,float3 position,__constref Surface s,float3 v) {
    field.bounce=0.;
    field.sky=1.;
#ifdef RAYSYNAPSE_GRID_FRONT
    bool search=false; // This variant always has points from the same view.
#elif defined(WEB)
    bool search=holds(PART_PROBES);
#else
    bool search=command.points==0;
#endif
    [branch] if(useField) {
#ifdef RAYSYNAPSE_EXPERIMENTAL_BLEND_POINTS
        uint base=uint(-frame.bounce.w);
        bool testPlane=search && command.cutDone==4u && a.surface.w<0. && a.detail.w==0. && lightSet[base+3u]==0u;
        [branch] if(!search || testPlane) {
            bool backed;
            field=fieldPoints(base,pointView,matteNormal(s),testPlane,backed);
            if(backed) search=false;
        }
        [branch] if(search) field=fieldLight(base,position,matteNormal(s),v);
#else
        [branch] if(search) field=fieldLight(uint(-frame.bounce.w),position,matteNormal(s),v);
        else field=fieldPoints(uint(-frame.bounce.w),pointView,matteNormal(s));
#endif
    }
    return search;
}
#endif
