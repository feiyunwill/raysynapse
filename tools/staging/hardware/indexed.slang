// SPDX-License-Identifier: MIT
struct Input {
    float2 position : TEXCOORD0;
    float3 color : TEXCOORD1;
};

struct Pixel {
    float4 position : SV_Position;
    float3 color : TEXCOORD0;
};

[shader("vertex")]
Pixel vertexMain(Input input) {
    Pixel result;
    result.position = float4(input.position, 0.25, 1.0);
    result.color = input.color;
    return result;
}

[shader("fragment")]
float4 fragmentMain(Pixel input) : SV_Target {
    return float4(input.color, 192.0 / 255.0);
}
