// SPDX-License-Identifier: MIT
#include "surface.slang"
RWStructuredBuffer<float> data : register(u0);

[numthreads(1,1,1)]
void checkFootprint() {
    float2 factor=sunPixelScale(data[0],float2(data[1],data[2]),float2(data[3],data[4]));
    data[5]=factor.x;
    data[6]=factor.y;
}
