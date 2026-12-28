// SPDX-License-Identifier: MIT
//! Native notification lifetimes on both sides of a GPU signal.

use super::{M2V_CB_SHARED_EVENT, M2vCallbackEvent, M2vObject, borrow_handle};
use crate::M2V_API as API;
use metal2vulkan_runtime::SharedEvent;
use std::ptr::null_mut;

#[test]
#[ignore = "requires a Vulkan device supported by metal2vulkan on Linux"]
fn only_an_encoded_signal_keeps_the_event_alive() {
    // SAFETY: -1 selects local events. Each handle is used only on its device
    // and destroyed once. Only weak references outlive the event handles.
    unsafe {
        let dev = (API.device_create)(-1);
        assert!(!dev.is_null());
        let queue = (API.queue_create)(dev, 0);
        assert_ne!(queue, 0);
        let cb = (API.cmdbuf_create)(dev, queue);
        assert!(!cb.is_null());
        for cookie in [1, 2] {
            let mut current = 0;
            let id = (API.shared_event_create)(dev, 0, -1, &mut current);
            assert_ne!(id, 0);
            let Some(M2vObject::SharedEvent(event)) = borrow_handle(id) else {
                panic!("expected a shared event");
            };
            let weak = SharedEvent::downgrade(event);
            (API.shared_event_notify)(dev, id, 7, cookie);
            if cookie == 2 {
                (API.cmdbuf_signal_event)(cb, id, 11);
            }
            (API.object_destroy)(dev, id);
            assert_eq!(weak.is_live(), cookie == 2);
        }
        let mut out = M2vCallbackEvent::default();
        assert_eq!((API.device_wait_callbacks)(dev, &mut out, 1, 0), 0);
        assert_eq!((API.cmdbuf_commit)(cb), 1);
        let (mut status, mut error) = (0, 0);
        (API.cmdbuf_wait_completed)(cb, &mut status, &mut error, null_mut(), null_mut());
        assert_eq!((status, error), (4, 0));
        (API.cmdbuf_destroy)(cb);
        assert_eq!((API.device_wait_callbacks)(dev, &mut out, 1, 3000), 1);
        assert_eq!(
            (out.kind, out.cookie, out.value),
            (M2V_CB_SHARED_EVENT, 2, 11)
        );
        assert_eq!((API.device_wait_callbacks)(dev, &mut out, 1, 0), 0);
        (API.object_destroy)(dev, queue);
        (API.device_destroy)(dev);
    }
}
