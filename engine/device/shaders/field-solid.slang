// SPDX-License-Identifier: MIT
// One phase visits 32 of a fixed probe's 256 directions. Sampling the
// backs of thin surfaces can put alternate phases on either side of 25%.
// Keep the decision from the last complete sweep until the next is ready.
static const uint fieldRays=32u;
uint fieldSolidState(uint previous,uint backs,bool stationary) {
    // The low 19 bits belong to age and relocation. In the high bits store
    // a partial sum (19..26), phase count (27..29), ready (30), solid (31).
    const uint ready=1u<<30u,solid=1u<<31u;
    uint immediate=backs>fieldRays/4u?solid:0u;
    // Do not wait for a sweep when a wall moves over a probe.
    if(!stationary || backs>=fieldRays/2u) return immediate;
    uint sum=((previous>>19u)&255u)+backs;
    uint count=((previous>>27u)&7u)+1u;
    if(count==8u) return ready|(sum>8u*fieldRays/4u?solid:0u);
    uint decision=(previous&ready)!=0u?previous&(ready|solid):immediate;
    return (sum<<19u)|(count<<27u)|decision;
}
