#import <AppKit/AppKit.h>
#import <ApplicationServices/ApplicationServices.h>
#import <CoreGraphics/CoreGraphics.h>
#import <stdbool.h>
#import <unistd.h>

static __weak NSWindow *g_overlay_window = nil;
static id g_app_activate_observer = nil;
static id g_active_space_observer = nil;
static pid_t g_last_external_pid = 0;

// Follow controller state:
// mode: 0 = fixed, 1 = active display, 2 = active window
// anchor: 0 = top_right, 1 = top_center, 2 = bottom_center, 3 = bottom_right
static int g_follow_mode = 0;
static int g_follow_anchor = 2;
static BOOL g_follow_paused = NO;
static CFAbsoluteTime g_last_programmatic_move_time = 0.0;

// Saved relative position on screen for Active Display mode (ratios in [0, 1])
static BOOL g_has_display_ratio = NO;
static CGFloat g_display_rel_x = 0.5;
static CGFloat g_display_rel_y = 0.05;

// AXObserver state for smooth Active Window tracking
static AXObserverRef g_ax_observer = NULL;
static AXUIElementRef g_ax_app = NULL;
static AXUIElementRef g_ax_focused_win = NULL;
static pid_t g_ax_observed_pid = 0;

// Fallback polling timer when in Active Window mode without Accessibility permission
static NSTimer *g_window_poll_timer = nil;

static void lt_schedule_follow_update(void);
static void lt_detach_ax_observer(void);
static void lt_attach_ax_observer_for_pid(pid_t pid);
static void lt_sync_poll_timer(void);

static CGFloat lt_primary_screen_height(void) {
    NSArray<NSScreen *> *screens = [NSScreen screens];
    if (screens.count == 0) {
        return 0.0;
    }
    return screens.firstObject.frame.size.height;
}

static NSRect lt_cg_rect_to_appkit(CGRect cgRect) {
    CGFloat primaryH = lt_primary_screen_height();
    return NSMakeRect(
        cgRect.origin.x,
        primaryH - cgRect.origin.y - cgRect.size.height,
        cgRect.size.width,
        cgRect.size.height
    );
}

static CGRect lt_appkit_rect_to_cg(NSRect nsRect) {
    CGFloat primaryH = lt_primary_screen_height();
    return CGRectMake(
        nsRect.origin.x,
        primaryH - nsRect.origin.y - nsRect.size.height,
        nsRect.size.width,
        nsRect.size.height
    );
}

static NSScreen *lt_screen_containing_cg_rect(CGRect cgRect) {
    NSArray<NSScreen *> *screens = [NSScreen screens];
    if (screens.count == 0) {
        return [NSScreen mainScreen];
    }
    NSRect nsRect = lt_cg_rect_to_appkit(cgRect);
    NSPoint center = NSMakePoint(NSMidX(nsRect), NSMidY(nsRect));
    for (NSScreen *screen in screens) {
        if (NSPointInRect(center, screen.frame)) {
            return screen;
        }
    }
    NSScreen *best = screens.firstObject;
    CGFloat bestArea = -1.0;
    for (NSScreen *screen in screens) {
        NSRect inter = NSIntersectionRect(nsRect, screen.frame);
        CGFloat area = inter.size.width * inter.size.height;
        if (area > bestArea) {
            bestArea = area;
            best = screen;
        }
    }
    return best;
}

static BOOL lt_topmost_cg_window_bounds(pid_t pid, CGRect *outBounds) {
    if (pid <= 0 || outBounds == NULL) {
        return NO;
    }
    CFArrayRef list = CGWindowListCopyWindowInfo(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
        kCGNullWindowID
    );
    if (list == NULL) {
        return NO;
    }

    BOOL found = NO;
    NSArray *windows = (__bridge_transfer NSArray *)list;
    for (NSDictionary *info in windows) {
        NSNumber *ownerPid = info[(__bridge NSString *)kCGWindowOwnerPID];
        if (ownerPid.intValue != pid) {
            continue;
        }
        NSNumber *layer = info[(__bridge NSString *)kCGWindowLayer];
        if (layer != nil && layer.intValue != 0) {
            continue;
        }
        NSNumber *alpha = info[(__bridge NSString *)kCGWindowAlpha];
        if (alpha != nil && alpha.doubleValue <= 0.01) {
            continue;
        }
        NSDictionary *boundsDict = info[(__bridge NSString *)kCGWindowBounds];
        if (boundsDict == nil) {
            continue;
        }
        CGRect rect = CGRectZero;
        if (!CGRectMakeWithDictionaryRepresentation((__bridge CFDictionaryRef)boundsDict, &rect)) {
            continue;
        }
        if (rect.size.width < 200.0 || rect.size.height < 120.0) {
            continue;
        }
        *outBounds = rect;
        found = YES;
        break;
    }
    return found;
}

static BOOL lt_ax_focused_window_bounds(pid_t pid, CGRect *outBounds) {
    if (pid <= 0 || outBounds == NULL || !AXIsProcessTrusted()) {
        return NO;
    }
    AXUIElementRef appRef = AXUIElementCreateApplication(pid);
    if (appRef == NULL) {
        return NO;
    }
    CFTypeRef winVal = NULL;
    AXError err = AXUIElementCopyAttributeValue(appRef, kAXFocusedWindowAttribute, &winVal);
    if (err != kAXErrorSuccess || winVal == NULL) {
        err = AXUIElementCopyAttributeValue(appRef, kAXMainWindowAttribute, &winVal);
    }
    CFRelease(appRef);
    if (err != kAXErrorSuccess || winVal == NULL) {
        return NO;
    }

    AXUIElementRef winRef = (AXUIElementRef)winVal;
    CFTypeRef posVal = NULL;
    CFTypeRef sizeVal = NULL;
    CGPoint pt = CGPointZero;
    CGSize sz = CGSizeZero;
    BOOL ok = NO;

    if (AXUIElementCopyAttributeValue(winRef, kAXPositionAttribute, &posVal) == kAXErrorSuccess &&
        AXUIElementCopyAttributeValue(winRef, kAXSizeAttribute, &sizeVal) == kAXErrorSuccess &&
        posVal != NULL && sizeVal != NULL &&
        CFGetTypeID(posVal) == AXValueGetTypeID() &&
        CFGetTypeID(sizeVal) == AXValueGetTypeID() &&
        AXValueGetValue((AXValueRef)posVal, kAXValueCGPointType, &pt) &&
        AXValueGetValue((AXValueRef)sizeVal, kAXValueCGSizeType, &sz)) {
        if (sz.width >= 200.0 && sz.height >= 120.0) {
            *outBounds = CGRectMake(pt.x, pt.y, sz.width, sz.height);
            ok = YES;
        }
    }

    if (posVal != NULL) CFRelease(posVal);
    if (sizeVal != NULL) CFRelease(sizeVal);
    CFRelease(winRef);
    return ok;
}

static NSRect lt_screen_usable_bounds_allow_dock(NSScreen *screen) {
    // Allow placing the HUD anywhere inside the full display frame (including
    // beside the bottom Dock, matching Windows taskbar placement), while keeping
    // the top edge safely below the menu bar / notch.
    NSRect full = screen.frame;
    NSRect vis = screen.visibleFrame;
    CGFloat topInset = MAX(0.0, NSMaxY(full) - NSMaxY(vis));
    return NSMakeRect(
        full.origin.x,
        full.origin.y,
        full.size.width,
        MAX(1.0, full.size.height - topInset)
    );
}

static void lt_capture_current_display_ratio(void) {
    NSWindow *win = g_overlay_window;
    if (win == nil) {
        return;
    }
    NSRect frame = win.frame;
    NSScreen *screen = win.screen ?: [NSScreen mainScreen];
    if (screen == nil) {
        return;
    }
    NSRect bounds = lt_screen_usable_bounds_allow_dock(screen);
    CGFloat availW = MAX(1.0, bounds.size.width - frame.size.width);
    CGFloat availH = MAX(1.0, bounds.size.height - frame.size.height);
    CGFloat rx = (frame.origin.x - bounds.origin.x) / availW;
    CGFloat ry = (frame.origin.y - bounds.origin.y) / availH;
    g_display_rel_x = MIN(1.0, MAX(0.0, rx));
    g_display_rel_y = MIN(1.0, MAX(0.0, ry));
    g_has_display_ratio = YES;
}

static void lt_move_overlay_to_cg_origin(CGFloat cgX, CGFloat cgY) {
    NSWindow *win = g_overlay_window;
    if (win == nil || g_follow_paused) {
        return;
    }
    NSRect frame = win.frame;
    CGRect targetCG = CGRectMake(cgX, cgY, frame.size.width, frame.size.height);
    NSRect targetNS = lt_cg_rect_to_appkit(targetCG);
    if (fabs(frame.origin.x - targetNS.origin.x) < 1.0 &&
        fabs(frame.origin.y - targetNS.origin.y) < 1.0) {
        return;
    }
    g_last_programmatic_move_time = CFAbsoluteTimeGetCurrent();
    [win setFrameOrigin:targetNS.origin];
}

static void lt_apply_follow_position(void) {
    NSWindow *win = g_overlay_window;
    if (win == nil || g_follow_paused || g_follow_mode == 0) {
        return;
    }
    pid_t pid = g_last_external_pid;
    if (pid <= 0 || pid == getpid()) {
        return;
    }

    CGRect targetBounds = CGRectZero;
    BOOL haveBounds = NO;
    if (g_follow_mode == 2 && AXIsProcessTrusted()) {
        haveBounds = lt_ax_focused_window_bounds(pid, &targetBounds);
    }
    if (!haveBounds) {
        haveBounds = lt_topmost_cg_window_bounds(pid, &targetBounds);
    }
    if (!haveBounds) {
        return;
    }

    NSScreen *screen = lt_screen_containing_cg_rect(targetBounds);
    if (screen == nil) {
        return;
    }

    NSRect winFrame = win.frame;
    CGFloat winW = winFrame.size.width;
    CGFloat winH = winFrame.size.height;

    if (g_follow_mode == 1) {
        // Active Display mode: preserve the user's relative (x, y) placement across
        // monitors, including beside the bottom Dock. If already on the target screen,
        // keep the exact current spot without snapping above the Dock.
        if (!g_has_display_ratio) {
            lt_capture_current_display_ratio();
        }
        if (win.screen != nil && [win.screen isEqual:screen]) {
            return;
        }
        NSRect bounds = lt_screen_usable_bounds_allow_dock(screen);
        CGFloat availW = MAX(0.0, bounds.size.width - winW);
        CGFloat availH = MAX(0.0, bounds.size.height - winH);
        CGFloat nsX = bounds.origin.x + availW * g_display_rel_x;
        CGFloat nsY = bounds.origin.y + availH * g_display_rel_y;
        CGRect cgTarget = lt_appkit_rect_to_cg(NSMakeRect(nsX, nsY, winW, winH));
        lt_move_overlay_to_cg_origin(cgTarget.origin.x, cgTarget.origin.y);
        return;
    }

    // Active Window mode: dock to chosen anchor edge of the focused external window.
    NSRect screenFrame = screen.frame;
    BOOL likelyFullscreen = targetBounds.size.height >= screenFrame.size.height * 0.96 &&
                            targetBounds.size.width >= screenFrame.size.width * 0.96;
    CGRect clampCG = lt_appkit_rect_to_cg(
        likelyFullscreen ? screenFrame : lt_screen_usable_bounds_allow_dock(screen)
    );

    CGFloat margin = 16.0;
    CGFloat rawX = 0.0;
    CGFloat rawY = 0.0;
    switch (g_follow_anchor) {
        case 0: // TopRight
            rawX = targetBounds.origin.x + targetBounds.size.width - winW - margin;
            rawY = targetBounds.origin.y + margin;
            break;
        case 1: // TopCenter
            rawX = targetBounds.origin.x + (targetBounds.size.width - winW) * 0.5;
            rawY = targetBounds.origin.y + margin;
            break;
        case 3: // BottomRight
            rawX = targetBounds.origin.x + targetBounds.size.width - winW - margin;
            rawY = targetBounds.origin.y + targetBounds.size.height - winH - margin;
            break;
        case 2: // BottomCenter (default)
        default:
            rawX = targetBounds.origin.x + (targetBounds.size.width - winW) * 0.5;
            rawY = targetBounds.origin.y + targetBounds.size.height - winH - margin;
            break;
    }

    CGFloat maxX = clampCG.origin.x + MAX(0.0, clampCG.size.width - winW);
    CGFloat maxY = clampCG.origin.y + MAX(0.0, clampCG.size.height - winH);
    CGFloat clampedX = MIN(MAX(rawX, clampCG.origin.x), maxX);
    CGFloat clampedY = MIN(MAX(rawY, clampCG.origin.y), maxY);
    lt_move_overlay_to_cg_origin(clampedX, clampedY);
}

static void lt_schedule_follow_update(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        lt_apply_follow_position();
    });
}

static void lt_rebind_focused_window_notifications(void) {
    if (g_ax_observer == NULL || g_ax_app == NULL) {
        return;
    }
    if (g_ax_focused_win != NULL) {
        AXObserverRemoveNotification(g_ax_observer, g_ax_focused_win, kAXMovedNotification);
        AXObserverRemoveNotification(g_ax_observer, g_ax_focused_win, kAXResizedNotification);
        CFRelease(g_ax_focused_win);
        g_ax_focused_win = NULL;
    }
    CFTypeRef winVal = NULL;
    if (AXUIElementCopyAttributeValue(g_ax_app, kAXFocusedWindowAttribute, &winVal) == kAXErrorSuccess &&
        winVal != NULL) {
        g_ax_focused_win = (AXUIElementRef)winVal;
        AXObserverAddNotification(g_ax_observer, g_ax_focused_win, kAXMovedNotification, NULL);
        AXObserverAddNotification(g_ax_observer, g_ax_focused_win, kAXResizedNotification, NULL);
    }
}

static void lt_ax_callback(
    AXObserverRef observer,
    AXUIElementRef element,
    CFStringRef notification,
    void *refcon
) {
    (void)observer;
    (void)element;
    (void)refcon;
    if (notification != NULL &&
        (CFStringCompare(notification, kAXFocusedWindowChangedNotification, 0) == kCFCompareEqualTo ||
         CFStringCompare(notification, kAXMainWindowChangedNotification, 0) == kCFCompareEqualTo)) {
        lt_rebind_focused_window_notifications();
    }
    lt_schedule_follow_update();
}

static void lt_detach_ax_observer(void) {
    if (g_ax_observer != NULL) {
        if (g_ax_focused_win != NULL) {
            AXObserverRemoveNotification(g_ax_observer, g_ax_focused_win, kAXMovedNotification);
            AXObserverRemoveNotification(g_ax_observer, g_ax_focused_win, kAXResizedNotification);
        }
        if (g_ax_app != NULL) {
            AXObserverRemoveNotification(g_ax_observer, g_ax_app, kAXFocusedWindowChangedNotification);
            AXObserverRemoveNotification(g_ax_observer, g_ax_app, kAXMainWindowChangedNotification);
        }
        CFRunLoopRemoveSource(
            CFRunLoopGetMain(),
            AXObserverGetRunLoopSource(g_ax_observer),
            kCFRunLoopCommonModes
        );
        CFRelease(g_ax_observer);
        g_ax_observer = NULL;
    }
    if (g_ax_focused_win != NULL) {
        CFRelease(g_ax_focused_win);
        g_ax_focused_win = NULL;
    }
    if (g_ax_app != NULL) {
        CFRelease(g_ax_app);
        g_ax_app = NULL;
    }
    g_ax_observed_pid = 0;
}

static void lt_attach_ax_observer_for_pid(pid_t pid) {
    if (g_follow_mode != 2 || !AXIsProcessTrusted() || pid <= 0 || pid == getpid()) {
        lt_detach_ax_observer();
        return;
    }
    if (g_ax_observed_pid == pid && g_ax_observer != NULL) {
        return;
    }
    lt_detach_ax_observer();

    AXObserverRef observer = NULL;
    if (AXObserverCreate(pid, lt_ax_callback, &observer) != kAXErrorSuccess || observer == NULL) {
        return;
    }
    AXUIElementRef appRef = AXUIElementCreateApplication(pid);
    if (appRef == NULL) {
        CFRelease(observer);
        return;
    }

    g_ax_observer = observer;
    g_ax_app = appRef;
    g_ax_observed_pid = pid;

    AXObserverAddNotification(g_ax_observer, g_ax_app, kAXFocusedWindowChangedNotification, NULL);
    AXObserverAddNotification(g_ax_observer, g_ax_app, kAXMainWindowChangedNotification, NULL);
    lt_rebind_focused_window_notifications();

    CFRunLoopAddSource(
        CFRunLoopGetMain(),
        AXObserverGetRunLoopSource(g_ax_observer),
        kCFRunLoopCommonModes
    );
}

static void lt_apply_overlay_window_behavior(NSWindow *win) {
    if (win == nil) {
        return;
    }
    // Use NSPopUpMenuWindowLevel (101) — above NSStatusWindowLevel and full-screen
    // Spaces (Code - OSS / Zoom / Chrome) — paired with CanJoinAllSpaces |
    // FullScreenAuxiliary under Accessory activation policy.
    [win setLevel:NSPopUpMenuWindowLevel];
    [win setCollectionBehavior:
        NSWindowCollectionBehaviorCanJoinAllSpaces |
        NSWindowCollectionBehaviorFullScreenAuxiliary |
        NSWindowCollectionBehaviorStationary |
        NSWindowCollectionBehaviorIgnoresCycle
    ];
    [win setHidesOnDeactivate:NO];
    [win setCanHide:NO];
    [win setOpaque:NO];
    [win setBackgroundColor:[NSColor clearColor]];
    [win setHasShadow:NO];
}

static void lt_sync_poll_timer(void) {
    if (g_window_poll_timer != nil) {
        [g_window_poll_timer invalidate];
        g_window_poll_timer = nil;
    }
    if (g_follow_mode == 2 && !AXIsProcessTrusted()) {
        g_window_poll_timer = [NSTimer timerWithTimeInterval:0.25
                                                     repeats:YES
                                                       block:^(__unused NSTimer *timer) {
            if (g_follow_mode == 2 && !AXIsProcessTrusted()) {
                lt_apply_follow_position();
            } else {
                lt_sync_poll_timer();
            }
        }];
        [[NSRunLoop mainRunLoop] addTimer:g_window_poll_timer forMode:NSRunLoopCommonModes];
    }
}

static void lt_install_workspace_observers_if_needed(void) {
    if (g_app_activate_observer != nil) {
        return;
    }
    NSRunningApplication *front = [NSWorkspace sharedWorkspace].frontmostApplication;
    if (front != nil && front.processIdentifier != getpid()) {
        g_last_external_pid = front.processIdentifier;
    }

    NSNotificationCenter *nc = [NSWorkspace sharedWorkspace].notificationCenter;
    g_app_activate_observer = [nc
        addObserverForName:NSWorkspaceDidActivateApplicationNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(NSNotification *note) {
                    NSRunningApplication *app = note.userInfo[NSWorkspaceApplicationKey];
                    if (app == nil) {
                        return;
                    }
                    pid_t pid = app.processIdentifier;
                    if (pid == getpid()) {
                        return;
                    }
                    g_last_external_pid = pid;
                    if (g_follow_mode == 2) {
                        lt_attach_ax_observer_for_pid(pid);
                        lt_sync_poll_timer();
                    }
                    lt_schedule_follow_update();
                }];

    g_active_space_observer = [nc
        addObserverForName:NSWorkspaceActiveSpaceDidChangeNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(__unused NSNotification *note) {
                    NSWindow *win = g_overlay_window;
                    if (win != nil && win.isVisible) {
                        lt_apply_overlay_window_behavior(win);
                        [win orderFrontRegardless];
                    }
                    if (g_follow_mode != 0) {
                        lt_schedule_follow_update();
                        dispatch_after(
                            dispatch_time(DISPATCH_TIME_NOW, (int64_t)(0.35 * NSEC_PER_SEC)),
                            dispatch_get_main_queue(),
                            ^{
                                NSWindow *w2 = g_overlay_window;
                                if (w2 != nil && w2.isVisible) {
                                    [w2 orderFrontRegardless];
                                }
                                lt_apply_follow_position();
                            }
                        );
                    }
                }];
}

void lt_configure_overlay_window(void *ns_window_ptr) {
    if (ns_window_ptr == NULL) {
        return;
    }
    NSWindow *win = (__bridge NSWindow *)ns_window_ptr;
    void (^configure)(void) = ^{
        g_overlay_window = win;
        lt_apply_overlay_window_behavior(win);
        if (win.isVisible) {
            [win orderFrontRegardless];
        }

        lt_install_workspace_observers_if_needed();
        if (g_follow_mode != 0) {
            lt_schedule_follow_update();
        }
    };
    if ([NSThread isMainThread]) {
        configure();
    } else {
        dispatch_sync(dispatch_get_main_queue(), configure);
    }
}

void lt_macos_set_follow_config(void *ns_window_ptr, int mode, int anchor) {
    NSWindow *win = ns_window_ptr != NULL ? (__bridge NSWindow *)ns_window_ptr : g_overlay_window;
    dispatch_async(dispatch_get_main_queue(), ^{
        if (win != nil) {
            g_overlay_window = win;
        }
        int prevMode = g_follow_mode;
        g_follow_mode = mode;
        g_follow_anchor = anchor;
        lt_install_workspace_observers_if_needed();

        if (mode == 1 && (prevMode != 1 || !g_has_display_ratio)) {
            lt_capture_current_display_ratio();
        }
        if (mode == 2) {
            if (g_last_external_pid > 0 && g_last_external_pid != getpid()) {
                lt_attach_ax_observer_for_pid(g_last_external_pid);
            }
            lt_sync_poll_timer();
            lt_apply_follow_position();
        } else {
            lt_detach_ax_observer();
            lt_sync_poll_timer();
            if (mode == 1) {
                lt_apply_follow_position();
            }
        }
    });
}

void lt_macos_set_follow_paused(bool paused) {
    dispatch_async(dispatch_get_main_queue(), ^{
        g_follow_paused = paused ? YES : NO;
        if (!paused) {
            if (g_follow_mode == 1) {
                // User finished dragging in Active Display mode: adopt their new relative screen corner.
                lt_capture_current_display_ratio();
            } else if (g_follow_mode == 2) {
                lt_apply_follow_position();
            }
        }
    });
}

bool lt_macos_is_programmatic_move_recent(void) {
    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    return (now - g_last_programmatic_move_time) < 0.65;
}

bool lt_macos_accessibility_trusted(bool prompt) {
    if (!prompt) {
        return AXIsProcessTrusted() ? true : false;
    }
    NSDictionary *options = @{(__bridge NSString *)kAXTrustedCheckOptionPrompt: @YES};
    return AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)options) ? true : false;
}

void lt_macos_open_accessibility_settings(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        NSURL *url = [NSURL URLWithString:
            @"x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"];
        if (url != nil) {
            [[NSWorkspace sharedWorkspace] openURL:url];
        }
    });
}

bool lt_macos_set_clipboard_utf8(const char *utf8) {
    if (utf8 == NULL) {
        return false;
    }
    NSString *str = [NSString stringWithUTF8String:utf8];
    if (str == nil) {
        return false;
    }
    __block BOOL ok = NO;
    void (^writeBlock)(void) = ^{
        NSPasteboard *pb = [NSPasteboard generalPasteboard];
        [pb clearContents];
        ok = [pb setString:str forType:NSPasteboardTypeString];
    };
    if ([NSThread isMainThread]) {
        writeBlock();
    } else {
        dispatch_sync(dispatch_get_main_queue(), writeBlock);
    }
    return ok ? true : false;
}

// Returns:
//   0 = Cmd+V posted
//   1 = Accessibility not trusted (text stays in clipboard)
//   2 = Failed creating CGEvent
int lt_macos_paste_to_external_app(void) {
    if (!AXIsProcessTrusted()) {
        return 1;
    }

    __block BOOL wasSelfActive = NO;
    __block pid_t targetPid = g_last_external_pid;
    void (^checkBlock)(void) = ^{
        NSRunningApplication *selfApp = [NSRunningApplication currentApplication];
        wasSelfActive = selfApp.isActive;
        NSRunningApplication *front = [NSWorkspace sharedWorkspace].frontmostApplication;
        if (front != nil && front.processIdentifier != getpid()) {
            targetPid = front.processIdentifier;
            g_last_external_pid = targetPid;
        }
        if (wasSelfActive && targetPid > 0 && targetPid != getpid()) {
            NSRunningApplication *target =
                [NSRunningApplication runningApplicationWithProcessIdentifier:targetPid];
            if (target != nil) {
                [target activateWithOptions:0];
            }
        }
    };
    if ([NSThread isMainThread]) {
        checkBlock();
    } else {
        dispatch_sync(dispatch_get_main_queue(), checkBlock);
    }

    if (wasSelfActive && targetPid > 0 && targetPid != getpid()) {
        // Give AppKit/WindowServer a brief moment to hand focus back to the target app.
        usleep(75000);
    }

    CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStateCombinedSessionState);
    if (source == NULL) {
        return 2;
    }

    // Virtual key 9 = ANSI 'V'
    CGEventRef keyDown = CGEventCreateKeyboardEvent(source, (CGKeyCode)9, true);
    CGEventRef keyUp = CGEventCreateKeyboardEvent(source, (CGKeyCode)9, false);
    if (keyDown == NULL || keyUp == NULL) {
        if (keyDown != NULL) CFRelease(keyDown);
        if (keyUp != NULL) CFRelease(keyUp);
        CFRelease(source);
        return 2;
    }

    CGEventSetFlags(keyDown, kCGEventFlagMaskCommand);
    CGEventSetFlags(keyUp, kCGEventFlagMaskCommand);
    CGEventPost(kCGHIDEventTap, keyDown);
    usleep(12000);
    CGEventPost(kCGHIDEventTap, keyUp);

    CFRelease(keyDown);
    CFRelease(keyUp);
    CFRelease(source);
    return 0;
}
