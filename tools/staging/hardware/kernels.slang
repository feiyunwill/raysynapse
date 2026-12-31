// SPDX-License-Identifier: MIT
// Integer work with one possible answer, so that a skipped pass or a stale input changes the result.
#ifdef WORDS
[[vk::binding(8,0)]] RWStructuredBuffer<uint> output : register(u2);
[[vk::binding(9,0)]] RWStructuredBuffer<uint> request : register(u3);

[shader("compute")] [numthreads(16, 1, 1)]
void bump(uint3 id : SV_DispatchThreadID) { output[id.x] = output[id.x] * 3 + id.x + 1; }

[shader("compute")] [numthreads(8, 1, 1)]
void arguments(uint3 id : SV_DispatchThreadID) { output[id.x] = request[id.x]; }

[shader("compute")] [numthreads(1, 1, 1)]
void count(uint3 group : SV_GroupID) { output[group.x] = 100 + group.x; }
#endif

#ifdef INPUTS
#if INPUTS > 0
[[vk::binding(0,0)]] Texture2D<float4> input0 : register(t0);
#endif
#if INPUTS > 1
[[vk::binding(1,0)]] Texture2D<float4> input1 : register(t1);
#endif
#if INPUTS > 2
[[vk::binding(2,0)]] Texture2D<float4> input2 : register(t2);
[[vk::binding(3,0)]] Texture2D<float4> input3 : register(t3);
[[vk::binding(4,0)]] Texture2D<float4> input4 : register(t4);
#endif
#if INPUTS > 5
[[vk::binding(5,0)]] Texture2D<float4> input5 : register(t5);
#endif

uint2 sizeOf(Texture2D<float4> source) {
    uint width, height;
    source.GetDimensions(width, height);
    return uint2(width, height);
}

// Each input takes part with its own weight at the matching place.
uint4 weigh(uint4 sum, Texture2D<float4> source, uint2 at, uint2 size, uint order) {
    const uint2 texel = at * sizeOf(source) / size;
    return sum * 3 + uint4(round(source.Load(int3(int2(texel), 0)) * 255.)) + order;
}

uint4 gather(uint2 at, uint2 size) {
    uint4 sum = uint4(at.x + 11, at.y + 23, (at.x ^ at.y) + 37, 51);
#if INPUTS > 0
    sum = weigh(sum, input0, at, size, 0);
#endif
#if INPUTS > 1
    sum = weigh(sum, input1, at, size, 1);
#endif
#if INPUTS > 2
    sum = weigh(sum, input2, at, size, 2);
    sum = weigh(sum, input3, at, size, 3);
    sum = weigh(sum, input4, at, size, 4);
#endif
#if INPUTS > 5
    sum = weigh(sum, input5, at, size, 5);
#endif
    return sum;
}

#ifdef OUTPUTS
[[vk::binding(6,0)]] [format("rgba8")] WTexture2D<float4> output0 : register(u0);
#if OUTPUTS > 1
[[vk::binding(7,0)]] [format("rgba8")] WTexture2D<float4> output1 : register(u1);
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void mix(uint3 id : SV_DispatchThreadID) {
    uint width, height;
    output0.GetDimensions(width, height);
    if (id.x >= width || id.y >= height) return;
    const uint4 sum = gather(id.xy, uint2(width, height));
    output0.Store(id.xy, float4(sum & 255) / 255.);
#if OUTPUTS > 1
    output1.Store(id.xy, float4((sum * 5 + 7) & 255) / 255.);
#endif
}
#else
[shader("fragment")]
float4 compose(float4 position : SV_Position) : SV_Target {
    uint2 size = sizeOf(input0);
    size = max(size, sizeOf(input1));
    size = max(size, sizeOf(input2));
    size = max(size, sizeOf(input3));
    size = max(size, sizeOf(input4));
    size = max(size, sizeOf(input5));
    return float4(gather(uint2(position.xy), size) & 255) / 255.;
}
#endif
#endif

#ifdef FULL
[shader("vertex")]
float4 full(uint id : SV_VertexID) : SV_Position {
    return float4(float2(id == 1 ? 3 : -1, id == 2 ? 3 : -1), 0.5, 1);
}
#endif
