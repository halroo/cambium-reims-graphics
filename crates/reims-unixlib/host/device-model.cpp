// SPDX-License-Identifier: MIT
// Format the same virtual device model as the x86-64 Metal bundle.
#include "RgfxDeviceName.hpp"
#include <string.h>

extern "C" size_t reims_device_model(const uint8_t *host, uint32_t length,
                                    uint8_t *out, size_t capacity)
{
    uint8_t model[kRgfxDeviceModelMax];
    const size_t size = rgfxDeviceModelX86(length, host, model);
    if (size <= capacity)
        memcpy(out, model, size);
    return size;
}
