// A Core Image kernel that takes each point of a picture from somewhere else. `map` says how far to the side and
// up (red and green; 0.5 means stay), in parts of `reach`. Core Image's own displacement filter cannot do this:
// it ignores a map that is the same everywhere.
//
// Made into Models/Remap-*.metallib by .github/workflows/kernel.yml (xcrun metal -fcikernel, metallib -cikernel).
#include <CoreImage/CoreImage.h>

extern "C" {
    namespace coreimage {
        float4 remap(sampler src, sampler map, float reach, destination dest) {
            float2 d = (map.sample(map.coord()).rg - 0.5) * reach;
            return src.sample(src.transform(dest.coord() + d));
        }
    }
}
