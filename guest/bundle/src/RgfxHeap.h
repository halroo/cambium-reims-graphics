/*
 * RgfxHeap: direct in-process dual-ABI MTLHeap wrapper over /reims/libm2v_unix.so.
 */

#ifndef RGFX_HEAP_H_
#define RGFX_HEAP_H_

#import <Metal/Metal.h>

#import "RgfxResource.h"

#ifdef __cplusplus
class RgfxSerializer;
#endif

NS_ASSUME_NONNULL_BEGIN

@interface RgfxHeap : RgfxResource <MTLHeap>

+ (nullable instancetype)heapWithDescriptor:(MTLHeapDescriptor *)descriptor
                                     device:(nullable id<MTLDevice>)device
                                 serializer:(nullable RgfxSerializer *)serializer;

#ifdef __cplusplus
+ (nullable instancetype)heapForDeviceWithDescriptor:(nullable MTLHeapDescriptor *)descriptor
                                           maxLength:(NSUInteger)maxLength
                                              device:(nullable id<MTLDevice>)device
                                          serializer:(nullable RgfxSerializer *)serializer;
#endif

@property(nonatomic, readonly, nullable) void *rgfxContents;

- (void)rgfxGiveRangeAt:(uint64_t)offset size:(uint64_t)size;

@end

#ifdef __cplusplus
MTLSizeAndAlign rgfxHeapTextureSizeAndAlign(RgfxSerializer *_Nullable serializer,
                                            MTLTextureDescriptor *_Nullable descriptor, Class cls,
                                            SEL cmd);
#endif

NS_ASSUME_NONNULL_END

#endif // RGFX_HEAP_H_
