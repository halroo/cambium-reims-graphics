/*
 * RgfxSharedEvent: see RgfxSharedEvent.h. Our own ObjC++.
 */

#import "RgfxSharedEvent.h"
#import "RgfxInterop.h"
#import "RgfxMetalPrivate.h"
#import "RgfxUnsupported.h"

#include "RgfxSerializer.hpp"

#include <mach/mach.h>

#include <mutex>

@protocol RgfxNativeSurfaceEvent <NSObject>
- (instancetype)initWithMachPort:(mach_port_t)port;
@property(nonatomic, readonly) mach_port_t eventPort;
@property(nonatomic) uint64_t signaledValue;
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)milliseconds;
- (void)notifyListener:(id)listener
               atValue:(uint64_t)value
                 block:(void (^)(id<RgfxNativeSurfaceEvent>, uint64_t))block;
@end

@protocol RgfxNativeSurfaceEventListener <NSObject>
- (instancetype)initWithDispatchQueue:(dispatch_queue_t)queue;
@end

@interface RgfxSharedEvent () <RgfxMetalSharedEventInternals>
@end

namespace {

bool rgfxSendRightOnly(mach_port_t port)
{
	if (!MACH_PORT_VALID(port))
		return false;
	mach_port_type_t type = 0;
	if (mach_port_type(mach_task_self(), port, &type) != KERN_SUCCESS)
		return false;
	return (type & MACH_PORT_TYPE_SEND) != 0 && (type & MACH_PORT_TYPE_RECEIVE) == 0;
}

} // namespace

@implementation RgfxSharedEvent {
	std::mutex _listenersLock;
	uint64_t _traceId;
	mach_port_t _eventPort;
	RgfxSharedEvent *_original;
	id<RgfxNativeSurfaceEvent> _surfaceEvent;
	NSMapTable<dispatch_queue_t, id> *_surfaceListeners;
}

+ (instancetype)sharedEventWithSurfaceEvent:(id<RgfxNativeSurfaceEvent>)surface
                                      label:(NSString *)label
                                     device:(id<MTLDevice>)device
                                 serializer:(RgfxSerializer *)serializer
{
	if (surface == nil || serializer == nullptr)
		return nil;
	mach_port_t port = surface.eventPort;
	if (!MACH_PORT_VALID(port))
		return nil;
	RgfxCreated created = serializer->bindSurfaceEvent(port);
	if (!created.posted)
		return nil;
	RgfxSharedEvent *event = [[RgfxSharedEvent alloc] initWithObjId:created.obj_id
	                                                         device:device
	                                                     serializer:serializer];
	if (event == nil)
		return nil;
	event->_traceId = RgfxNextTraceObjectId();
	event->_surfaceEvent = surface;
	event->_eventPort = port;
	event.label = label;
	return event;
}

+ (instancetype)sharedEventWithOptions:(NSInteger)options
                                device:(id<MTLDevice>)device
                            serializer:(RgfxSerializer *)serializer
{
	if (options != 0 && options != 1)
		return nil;
	return [self sharedEventWithInitialValue:0 device:device serializer:serializer];
}

+ (instancetype)sharedEventWithInitialValue:(uint64_t)initialValue
                                     device:(id<MTLDevice>)device
                                 serializer:(RgfxSerializer *)serializer
{
	// The Metal device opens IOGPU before constructing its serializer. Both
	// local and imported events use the IOSurface timeline bound to that GPU.
	if (serializer == nullptr || !serializer->sharesEvents())
		return nil;
	id<RgfxNativeSurfaceEvent> surface = [NSClassFromString(@"IOSurfaceSharedEvent") new];
	RgfxSharedEvent *event = [self sharedEventWithSurfaceEvent:surface
	                                                     label:nil
	                                                    device:device
	                                                serializer:serializer];
	if (event != nil && initialValue != 0)
		event.signaledValue = initialValue;
	return event;
}

+ (instancetype)sharedEventFromPort:(mach_port_t)port
                              label:(NSString *)label
                             device:(id<MTLDevice>)device
                         serializer:(RgfxSerializer *)serializer
{
	if (!rgfxSendRightOnly(port) || serializer == nullptr || !serializer->sharesEvents())
		return nil;
	id<RgfxNativeSurfaceEvent> surface =
	    [(id<RgfxNativeSurfaceEvent>)[NSClassFromString(@"IOSurfaceSharedEvent") alloc]
	        initWithMachPort:port];
	return [self sharedEventWithSurfaceEvent:surface
	                                   label:label
	                                  device:device
	                              serializer:serializer];
}

- (BOOL)rgfxIsAlias
{
	return _original != nil;
}

- (void)dealloc
{
	if (_original != nil)
		return;
	[self rgfxRetireThen:nullptr];
}

- (uint64_t)globalTraceObjectID
{
	return _traceId;
}

- (id)IOSurfaceSharedEvent
{
	if (_original != nil)
		return [_original IOSurfaceSharedEvent];
	return _surfaceEvent;
}

- (uint64_t)signaledValue
{
	if (_original != nil)
		return [_original signaledValue];
	return _surfaceEvent.signaledValue;
}

- (void)setSignaledValue:(uint64_t)signaledValue
{
	if (_original != nil) {
		[_original setSignaledValue:signaledValue];
		return;
	}
	_surfaceEvent.signaledValue = signaledValue;
	if (_serializer != nullptr)
		_serializer->setSharedEventValue([self rgfxObjId], signaledValue);
}

- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)milliseconds
{
	if (_original != nil)
		return [_original waitUntilSignaledValue:value timeoutMS:milliseconds];
	return [_surfaceEvent waitUntilSignaledValue:value timeoutMS:milliseconds];
}

- (void)notifyListener:(MTLSharedEventListener *)listener
               atValue:(uint64_t)value
                 block:(MTLSharedEventNotificationBlock)block
{
	if (block == nil)
		return;
	if (_original != nil) {
		__weak RgfxSharedEvent *weakSelf = self;
		MTLSharedEventNotificationBlock asked = [block copy];
		[_original notifyListener:listener
		                  atValue:value
		                    block:^(id<MTLSharedEvent> event, uint64_t at) {
			                    RgfxSharedEvent *strongSelf = weakSelf;
			                    asked(strongSelf ? strongSelf : event, at);
		                    }];
		return;
	}
	dispatch_queue_t queue = listener.dispatchQueue;
	if (queue == nil)
		queue = dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
	id native;
	{
		std::lock_guard<std::mutex> hold(_listenersLock);
		if (_surfaceListeners == nil)
			_surfaceListeners = [NSMapTable strongToStrongObjectsMapTable];
		native = [_surfaceListeners objectForKey:queue];
		if (native == nil) {
			native = [(id<RgfxNativeSurfaceEventListener>)[NSClassFromString(
			    @"IOSurfaceSharedEventListener") alloc] initWithDispatchQueue:queue];
			if (native != nil)
				[_surfaceListeners setObject:native forKey:queue];
		}
	}
	if (native == nil)
		return;
	__weak RgfxSharedEvent *weakEvent = self;
	MTLSharedEventNotificationBlock copied = [block copy];
	[_surfaceEvent notifyListener:native
	                      atValue:value
	                        block:^(id<RgfxNativeSurfaceEvent> source, uint64_t at) {
		                        (void)source;
		                        if (RgfxSharedEvent *event = weakEvent)
			                        copied(event, at);
	                        }];
}

- (mach_port_t)eventPort
{
	return _eventPort;
}

- (uint64_t)labelTraceID
{
	return 0;
}

- (MTLSharedEventHandle *)newSharedEventHandle
{
	if ([self eventPort] == MACH_PORT_NULL) {
		RGFX_UNSUPPORTED("shared event handles without an event port");
		return nil;
	}
	return [[MTLSharedEventHandle alloc] initWithSharedEvent:self];
}

- (BOOL)supportsRollback
{
	return NO;
}

+ (BOOL)supportsSecureCoding
{
	return YES;
}

- (void)encodeWithCoder:(NSCoder *)coder
{
	if (![coder isKindOfClass:[NSXPCCoder class]])
		@throw [NSException exceptionWithName:NSInvalidArgumentException
		                               reason:@"This object may only be encoded by an NSXPCCoder."
		                             userInfo:nil];
	[coder encodeObject:[self newSharedEventHandle] forKey:@"handle"];
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-designated-initializers"
- (instancetype)initWithCoder:(NSCoder *)coder
{
	if (![coder isKindOfClass:[NSXPCCoder class]])
		@throw [NSException exceptionWithName:NSInvalidArgumentException
		                               reason:@"This object may only be decoded by an NSXPCCoder."
		                             userInfo:nil];
	MTLSharedEventHandle *handle = [coder decodeObjectOfClass:[MTLSharedEventHandle class]
	                                                   forKey:@"handle"];
	id<MTLDevice> device = MTLCreateSystemDefaultDevice();
	return handle != nil ? (id)[device newSharedEventWithHandle:handle] : nil;
}
#pragma clang diagnostic pop

@end
