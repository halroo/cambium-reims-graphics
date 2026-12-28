/*
 * RgfxBuffer: direct in-process dual-ABI MTLBuffer wrapper over /reims/libm2v_unix.so.
 */

#ifndef RGFX_BUFFER_H_
#define RGFX_BUFFER_H_

#import <Metal/Metal.h>

#import "RgfxResource.h"

#ifdef __cplusplus
class RgfxSerializer;
class RgfxSlabs;
#endif

NS_ASSUME_NONNULL_BEGIN

static const MTLResourceOptions kRgfxOptionBit18 = (MTLResourceOptions)1 << 18;

static inline BOOL RgfxMakesNoResourceOf(MTLResourceOptions options)
{
	return (options & kRgfxOptionBit18) != 0;
}

@interface RgfxBuffer : RgfxResource <MTLBuffer>

+ (nullable instancetype)bufferWithLength:(NSUInteger)length
                                  options:(MTLResourceOptions)options
                                   device:(nullable id<MTLDevice>)device
                               serializer:(nullable RgfxSerializer *)serializer;

/// The CPU's address of `buffer`'s memory, as its `contents` answers, for the bundle's own reads: a
/// function, which ARC does not extend. Metal's -contents returns a pointer into its receiver
/// (NS_RETURNS_INNER_POINTER), and ARC keeps a receiver read from a local variable or a parameter
/// alive for that pointer by retaining and autoreleasing it before the message: the buffer, and the
/// slab or pool memory it holds, then lives until the calling thread's autorelease pool drains,
/// which on an app's thread with no pool of its own is when the thread ends: a loop there making
/// and freeing Managed textures kept every texture's CPU copy (tests/bundle_autorelease_check.py
/// fails such a send). The caller keeps the buffer while it uses the pointer, in an object that
/// holds it or in a variable of precise lifetime (NS_VALID_UNTIL_END_OF_SCOPE). NULL for nil and
/// for a Private buffer; another class's buffer (a test's) answers its own -contents.
void *_Nullable RgfxBufferContents(__unsafe_unretained id<MTLBuffer> _Nullable buffer);

#ifdef __cplusplus
+ (nullable instancetype)bufferForDeviceWithLength:(NSUInteger)length
                                           options:(MTLResourceOptions)options
                                             bytes:(nullable const void *)bytes
                                         maxLength:(NSUInteger)maxLength
                                             slabs:(nullable RgfxSlabs *)slabs
                                            device:(nullable id<MTLDevice>)device
                                        serializer:(nullable RgfxSerializer *)serializer;

+ (nullable instancetype)bufferWithBytesNoCopy:(nullable void *)pointer
                                        length:(NSUInteger)length
                                       options:(MTLResourceOptions)options
                                   deallocator:(nullable void (^)(void *_Nullable, NSUInteger))deallocator
                                     maxLength:(NSUInteger)maxLength
                                         slabs:(nullable RgfxSlabs *)slabs
                                        device:(nullable id<MTLDevice>)device
                                    serializer:(nullable RgfxSerializer *)serializer;
#endif

- (BOOL)rgfxOverCallerBytes;
- (uint64_t)rgfxRangeObjId;

- (nullable instancetype)initWithObjId:(uint64_t)objId
                            gpuAddress:(uint64_t)gpuAddress
                                length:(NSUInteger)length
                               options:(MTLResourceOptions)options
                              contents:(nullable void *)contents
                           deallocator:(nullable void (^)(void))deallocator
                                device:(nullable id<MTLDevice>)device
                            serializer:(nullable RgfxSerializer *)serializer
    NS_DESIGNATED_INITIALIZER;

- (instancetype)initWithObjId:(uint64_t)objId
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_UNAVAILABLE;

@end

NS_ASSUME_NONNULL_END

#endif // RGFX_BUFFER_H_
