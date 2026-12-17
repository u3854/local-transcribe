#import <AppKit/AppKit.h>

void lt_configure_overlay_window(void *ns_window_ptr) {
    if (ns_window_ptr == NULL) {
        return;
    }
    NSWindow *win = (__bridge NSWindow *)ns_window_ptr;
    dispatch_async(dispatch_get_main_queue(), ^{
        // Float above normal and full-screen macOS Spaces (e.g., full-screen Zoom/Teams)
        [win setLevel:NSStatusWindowLevel];
        [win setCollectionBehavior:
            NSWindowCollectionBehaviorCanJoinAllSpaces |
            NSWindowCollectionBehaviorFullScreenAuxiliary |
            NSWindowCollectionBehaviorStationary
        ];
        [win setHidesOnDeactivate:NO];
        [win setOpaque:NO];
        [win setBackgroundColor:[NSColor clearColor]];
        [win setHasShadow:NO];
    });
}
