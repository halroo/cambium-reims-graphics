/*
 * RgfxArgumentEncoder: direct in-process dual-ABI MTLArgumentEncoder wrapper.
 */

#ifndef RGFX_ARGUMENT_ENCODER_H_
#define RGFX_ARGUMENT_ENCODER_H_

#import <Metal/Metal.h>

#import "RgfxResource.h"

#ifdef __cplusplus
#include <memory>

#include "RgfxArgumentLayout.hpp"

class RgfxSerializer;
#endif

@class RgfxFunction;

NS_ASSUME_NONNULL_BEGIN

@interface RgfxArgumentEncoder : RgfxResource <MTLArgumentEncoder>

#ifdef __cplusplus
- (instancetype)initWithLayout:(std::shared_ptr<const RgfxArgLayout>)layout
                        device:(nullable id<MTLDevice>)device
                    serializer:(nullable RgfxSerializer *)serializer;

+ (nullable instancetype)encoderOfArguments:(NSArray<MTLArgumentDescriptor *> *)arguments
                                     device:(nullable id<MTLDevice>)device
                                 serializer:(nullable RgfxSerializer *)serializer;

+ (nullable instancetype)encoderOfFunction:(RgfxFunction *)function
                               bufferIndex:(NSUInteger)bufferIndex
                                    device:(nullable id<MTLDevice>)device
                                serializer:(nullable RgfxSerializer *)serializer;

+ (nullable instancetype)encoderOfBinding:(id<MTLBufferBinding>)binding
                                   device:(nullable id<MTLDevice>)device
                               serializer:(nullable RgfxSerializer *)serializer;

@property(nonatomic, readonly) std::shared_ptr<const RgfxArgLayout> rgfxLayout;
#endif

@end

void RgfxNoteArgumentBinding(id<MTLBinding> binding, RgfxFunction *function);
NSArray<MTLArgumentDescriptor *> *_Nullable RgfxDescriptorsOfArguments(MTLStructType *type);

NS_ASSUME_NONNULL_END

#endif // RGFX_ARGUMENT_ENCODER_H_
