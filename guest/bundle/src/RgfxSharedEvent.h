/*
 * RgfxSharedEvent: direct in-process + cross-process MTLSharedEvent wrapper
 * backed by kernel IOSurfaceSharedEvent + cross-ABI event FD (`0x206`).
 */

#ifndef RGFX_SHARED_EVENT_H_
#define RGFX_SHARED_EVENT_H_

#import <Metal/Metal.h>

#import "RgfxResource.h"

#ifdef __cplusplus
class RgfxSerializer;
#endif

NS_ASSUME_NONNULL_BEGIN

@interface RgfxSharedEvent : RgfxResource <MTLSharedEvent, NSSecureCoding>

+ (nullable instancetype)sharedEventWithInitialValue:(uint64_t)initialValue
                                              device:(nullable id<MTLDevice>)device
                                          serializer:(nullable RgfxSerializer *)serializer;

+ (nullable instancetype)sharedEventWithOptions:(NSInteger)options
                                         device:(nullable id<MTLDevice>)device
                                     serializer:(nullable RgfxSerializer *)serializer;

+ (nullable instancetype)sharedEventFromPort:(mach_port_t)port
                                       label:(nullable NSString *)label
                                      device:(nullable id<MTLDevice>)device
                                  serializer:(nullable RgfxSerializer *)serializer;

@property(nonatomic, readonly) BOOL rgfxIsAlias;

- (mach_port_t)eventPort;

@end

NS_ASSUME_NONNULL_END

#endif // RGFX_SHARED_EVENT_H_
