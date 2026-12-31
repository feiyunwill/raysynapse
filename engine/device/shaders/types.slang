#ifdef ENGINE_EXPERIMENTAL_VULKAN
#include "vulkan-half.slang"
#endif

// The nearest value that a 16-bit float holds, for one half of a finer number that two such texels store together.
// The other half is value - halfPart(value). Expects at most 65504 on either side of 0.
float3 halfPart(float3 value) {
#ifdef ENGINE_EXPERIMENTAL_VULKAN
    // A driver may take unpacking after packing for the value itself, and then the other half is 0. Round to the
    // spacing of 16-bit floats instead.
    float3 spacing=max(asfloat(asuint(abs(value))&0x7f800000u),1./16384.)/1024.;
    return round(value/spacing)*spacing;
#else
    return f16tof32(f32tof16(value));
#endif
}

// The C++ side stores column vectors. Explicit columns keep storage buffer layouts
// identical across DXIL, WGSL and SPIR-V, including inverse transpose and previous transforms.
struct Transform {
    float4 x, y, z, w;
    float4 apply(float4 v) { return x * v.x + y * v.y + z * v.z + w * v.w; }
};
struct Instance {
    Transform world, normal, previous;
    float4 base, emissive, surface, detail;
};
// DrawStyle::layers. The sign of this value says whether the draw reflects.
uint lightLayers(Instance a) { return uint(abs(a.emissive.w))&0xffffu; }
// DrawStyle::cutaway, the bit above the layers.
bool cutsAway(Instance a) { return (uint(abs(a.emissive.w))&65536u)!=0u; }
// Scene::deform has the draw: a skinned body or something else that changes its shape. The bit above that.
bool bends(Instance a) { return (uint(abs(a.emissive.w))&131072u)!=0u; }
bool weathers(Instance a) { return (uint(abs(a.emissive.w))&262144u)==0u; }
// `word` is zero or one more than the layers the sun leaves out. See gpu::detail::layerWord.
bool sunReaches(float word,Instance a) { return word<=1. || (lightLayers(a)&~(uint(word)-1u))!=0u; }
#ifdef CLUSTERS // Read from buffers. The WGSL target takes every semantic for a vertex attribute.
struct Input {
    float3 position,normal;
    float2 uv;
    float4 tangent,color;
    bool posed;    // It follows joints. Its colour is then its own, unlike that of a posed vertex.
    float3 before; // Where they took it in the last frame.
};
#else
struct Input {
    float3 position : POSITION;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0;
    float4 tangent : TANGENT;
    float4 color : COLOR0;
};
#endif
