/*
 * RgfxMetalDevice (Sync): see RgfxMetalDevice+Sync.h. Slice 4 — the device's
 * sync-object factories. Our own ObjC++; the only Apple-private name is
 * RgfxMetalDevice's base (RgfxMetalPrivate.h).
 */

#import "RgfxMetalDevice+Sync.h"

#import "RgfxEvent.h"
#import "RgfxFence.h"
#import "RgfxSharedEvent.h"
#import "RgfxUnsupported.h"

#include "RgfxSerializer.hpp"

@implementation RgfxMetalDevice (Sync)

- (id<MTLEvent>)newEvent
{
	return [RgfxEvent eventWithDevice:self serializer:[self serializer]];
}

- (id<MTLFence>)newFence
{
	return [RgfxFence fenceWithDevice:self serializer:[self serializer]];
}

- (id<MTLSharedEvent>)newSharedEvent
{
	return [RgfxSharedEvent sharedEventWithInitialValue:0
	                                             device:self
	                                         serializer:[self serializer]];
}

- (id<MTLSharedEvent>)newSharedEventWithHandle:(MTLSharedEventHandle *)sharedEventHandle
{
	if (sharedEventHandle == nil)
		return nil;
	return [self rgfxSharedEventFromPort:[sharedEventHandle eventPort]
	                               label:sharedEventHandle.label];
}

- (id<MTLSharedEvent>)rgfxSharedEventFromPort:(mach_port_t)port label:(NSString *)label
{
	RgfxSerializer *serializer = [self serializer];
	if (serializer == nullptr || !serializer->sharesEvents()) {
		RGFX_UNSUPPORTED("shared events from another process where the kext or the host does not "
		                 "carry them");
		return nil;
	}
	return [RgfxSharedEvent sharedEventFromPort:port
	                                      label:label
	                                     device:self
	                                 serializer:serializer];
}

- (id<MTLEvent>)newEventWithOptions:(NSInteger)options
{
	return [RgfxEvent eventWithOptions:options device:self serializer:[self serializer]];
}

- (id<MTLSharedEvent>)newSharedEventWithOptions:(NSInteger)options
{
	return [RgfxSharedEvent sharedEventWithOptions:options
	                                        device:self
	                                    serializer:[self serializer]];
}

// A shared event over a Mach port (measured: _MTLDevice's, `@20@0:8I16`), another event's
// eventPort: unlabelled, as Metal's (oracle_events label).
- (id<MTLSharedEvent>)newSharedEventWithMachPort:(mach_port_t)port
{
	return [self rgfxSharedEventFromPort:port label:nil];
}

@end
