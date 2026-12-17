import AppKit
import CoreGraphics
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

struct CaptureTargetPayload: Encodable {
    let target_type: String
    let target_id: Int
    let title: String
    let app_name: String
    let bundle_id: String
    let process_id: Int
    let width: Int
    let height: Int
    let is_meeting_app: Bool
    let label: String
}

struct AppTargetPayload: Encodable {
    let process_id: Int
    let app_name: String
    let bundle_id: String
    let is_meeting_app: Bool
}

struct TargetListPayload: Encodable {
    let targets: [CaptureTargetPayload]
    let apps: [AppTargetPayload]
    let count: Int
}

struct GrabResultPayload: Encodable {
    let width: Int
    let height: Int
    let target_label: String
    let output_path: String
}

private let meetingBundlePrefixes: [String] = [
    "us.zoom.xos",
    "com.microsoft.teams",
    "com.microsoft.teams2",
    "com.cisco.webex",
    "com.webex.",
    "com.tinyspeck.slackmacgap",
    "com.google.Chrome",
    "com.apple.Safari",
    "company.thebrowser.Browser",
    "com.microsoft.edgemac",
    "com.brave.Browser",
    "org.mozilla.firefox",
]

private func isMeetingOrBrowserApp(_ bundleID: String) -> Bool {
    for prefix in meetingBundlePrefixes {
        if bundleID.hasPrefix(prefix) {
            return true
        }
    }
    return false
}

private func writeJSON<T: Encodable>(_ value: T) {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.withoutEscapingSlashes]
    if let data = try? encoder.encode(value),
       let text = String(data: data, encoding: .utf8) {
        print(text)
    }
}

private func parseArgs(_ args: [String]) -> [String: String] {
    var result: [String: String] = [:]
    var idx = 1
    while idx < args.count {
        let arg = args[idx]
        if arg.hasPrefix("--") {
            let key = String(arg.dropFirst(2))
            if idx + 1 < args.count && !args[idx + 1].hasPrefix("--") {
                result[key] = args[idx + 1]
                idx += 2
            } else {
                result[key] = "true"
                idx += 1
            }
        } else {
            idx += 1
        }
    }
    return result
}

private func listWindows() async throws {
    let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
    var windowTargets: [CaptureTargetPayload] = []

    for win in content.windows {
        guard win.isOnScreen, win.windowLayer == 0 else { continue }
        let w = Int(win.frame.width)
        let h = Int(win.frame.height)
        guard w >= 200, h >= 150 else { continue }

        let appName = win.owningApplication?.applicationName ?? "Unknown App"
        let bundleID = win.owningApplication?.bundleIdentifier ?? ""
        let pid = Int(win.owningApplication?.processID ?? 0)
        let rawTitle = (win.title ?? "").trimmingCharacters(in: .whitespacesAndNewlines)

        // Skip helper windows without titles unless they belong to known meeting apps
        let meeting = isMeetingOrBrowserApp(bundleID)
        if rawTitle.isEmpty && !meeting {
            continue
        }
        let title = rawTitle.isEmpty ? appName : rawTitle
        let label = title == appName ? appName : "\(appName) — \(title)"

        windowTargets.append(
            CaptureTargetPayload(
                target_type: "window",
                target_id: Int(win.windowID),
                title: title,
                app_name: appName,
                bundle_id: bundleID,
                process_id: pid,
                width: w,
                height: h,
                is_meeting_app: meeting,
                label: label
            )
        )
    }

    windowTargets.sort { lhs, rhs in
        if lhs.is_meeting_app != rhs.is_meeting_app {
            return lhs.is_meeting_app && !rhs.is_meeting_app
        }
        if lhs.app_name != rhs.app_name {
            return lhs.app_name.localizedCaseInsensitiveCompare(rhs.app_name) == .orderedAscending
        }
        return (lhs.width * lhs.height) > (rhs.width * rhs.height)
    }

    var displayTargets: [CaptureTargetPayload] = []
    for (idx, disp) in content.displays.enumerated() {
        let label = idx == 0 ? "Display \(idx + 1) (Main)" : "Display \(idx + 1)"
        displayTargets.append(
            CaptureTargetPayload(
                target_type: "display",
                target_id: Int(disp.displayID),
                title: label,
                app_name: "Display",
                bundle_id: "",
                process_id: 0,
                width: Int(disp.width),
                height: Int(disp.height),
                is_meeting_app: false,
                label: "\(label) (\(Int(disp.width))x\(Int(disp.height)))"
            )
        )
    }

    var seenAppKeys = Set<String>()
    var appTargets: [AppTargetPayload] = []
    for app in content.applications {
        let name = app.applicationName.trimmingCharacters(in: .whitespacesAndNewlines)
        let bid = app.bundleIdentifier.trimmingCharacters(in: .whitespacesAndNewlines)
        if name.isEmpty || bid.isEmpty {
            continue
        }
        // Skip Finder / Dock / Control Center noise for audio app list
        if bid == "com.apple.finder" || bid == "com.apple.dock" || bid == "com.apple.controlcenter" {
            continue
        }
        let key = "\(bid.lowercased())|\(name.lowercased())"
        if seenAppKeys.contains(key) {
            continue
        }
        seenAppKeys.insert(key)
        appTargets.append(
            AppTargetPayload(
                process_id: Int(app.processID),
                app_name: name,
                bundle_id: bid,
                is_meeting_app: isMeetingOrBrowserApp(bid)
            )
        )
    }
    appTargets.sort { lhs, rhs in
        if lhs.is_meeting_app != rhs.is_meeting_app {
            return lhs.is_meeting_app && !rhs.is_meeting_app
        }
        return lhs.app_name.localizedCaseInsensitiveCompare(rhs.app_name) == .orderedAscending
    }

    let combined = windowTargets + displayTargets
    writeJSON(TargetListPayload(targets: combined, apps: appTargets, count: combined.count))
}

@available(macOS 14.0, *)
private func grabTarget(
    targetType: String,
    targetID: Int,
    maxWidth: Int,
    quality: Double,
    excludePID: Int,
    outPath: String
) async throws {
    let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)

    let filter: SCContentFilter
    let rawWidth: Double
    let rawHeight: Double
    let targetLabel: String

    if targetType == "window" {
        guard let win = content.windows.first(where: { Int($0.windowID) == targetID }) else {
            fputs("Selected window (id=\(targetID)) is no longer visible on screen.\n", stderr)
            exit(4)
        }
        filter = SCContentFilter(desktopIndependentWindow: win)
        rawWidth = max(2.0, Double(win.frame.width))
        rawHeight = max(2.0, Double(win.frame.height))
        let appName = win.owningApplication?.applicationName ?? "Window"
        let winTitle = (win.title ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        targetLabel = winTitle.isEmpty ? appName : "\(appName) — \(winTitle)"
    } else {
        let disp: SCDisplay?
        if targetID > 0 {
            disp = content.displays.first(where: { Int($0.displayID) == targetID })
        } else {
            disp = content.displays.first
        }
        guard let selectedDisplay = disp else {
            fputs("Selected display (id=\(targetID)) is not available.\n", stderr)
            exit(4)
        }
        let excludedWindows: [SCWindow]
        if excludePID > 0 {
            excludedWindows = content.windows.filter { Int($0.owningApplication?.processID ?? 0) == excludePID }
        } else {
            excludedWindows = []
        }
        filter = SCContentFilter(display: selectedDisplay, excludingWindows: excludedWindows)
        rawWidth = max(2.0, Double(selectedDisplay.width))
        rawHeight = max(2.0, Double(selectedDisplay.height))
        targetLabel = "Display \(selectedDisplay.displayID)"
    }

    let config = SCStreamConfiguration()
    let targetW = maxWidth > 0 ? min(Int(rawWidth * 2.0), maxWidth) : Int(rawWidth)
    let clampedW = max(2, targetW - (targetW % 2))
    let scaledH = max(2, Int((rawHeight / rawWidth) * Double(clampedW)))
    let clampedH = scaledH - (scaledH % 2)

    config.width = clampedW
    config.height = max(2, clampedH)
    config.showsCursor = false
    config.capturesAudio = false

    let image = try await SCScreenshotManager.captureImage(
        contentFilter: filter,
        configuration: config
    )

    let outURL = URL(fileURLWithPath: outPath)
    let jpegType = UTType.jpeg.identifier as CFString
    guard let dest = CGImageDestinationCreateWithURL(outURL as CFURL, jpegType, 1, nil) else {
        fputs("Failed to create image destination at \(outPath)\n", stderr)
        exit(5)
    }
    let props: [CFString: Any] = [
        kCGImageDestinationLossyCompressionQuality: min(1.0, max(0.2, quality))
    ]
    CGImageDestinationAddImage(dest, image, props as CFDictionary)
    if !CGImageDestinationFinalize(dest) {
        fputs("Failed to write JPEG image to \(outPath)\n", stderr)
        exit(5)
    }

    writeJSON(
        GrabResultPayload(
            width: image.width,
            height: image.height,
            target_label: targetLabel,
            output_path: outPath
        )
    )
}

@MainActor
@main
struct SCScreenCaptureCLI {
    static func main() async {
        // Initialize WindowServer / CoreGraphics connection before SCScreenshotManager calls
        _ = CGMainDisplayID()
        let app = NSApplication.shared
        app.setActivationPolicy(.prohibited)

        let flags = parseArgs(CommandLine.arguments)
        do {
            if flags["list-windows"] == "true" {
                try await listWindows()
                return
            }

            if flags["grab"] == "true" {
                guard #available(macOS 14.0, *) else {
                    fputs("ScreenCaptureKit still capture requires macOS 14.0 or newer.\n", stderr)
                    exit(2)
                }
                guard let outPath = flags["out"], !outPath.isEmpty else {
                    fputs("Missing --out <path> for --grab.\n", stderr)
                    exit(2)
                }
                let targetType = flags["target-type"] ?? "display"
                let targetID = Int(flags["target-id"] ?? "0") ?? 0
                let maxWidth = Int(flags["max-width"] ?? "1280") ?? 1280
                let quality = Double(flags["quality"] ?? "0.82") ?? 0.82
                let excludePID = Int(flags["exclude-pid"] ?? "0") ?? 0
                try await grabTarget(
                    targetType: targetType,
                    targetID: targetID,
                    maxWidth: maxWidth,
                    quality: quality,
                    excludePID: excludePID,
                    outPath: outPath
                )
                return
            }

            fputs("Usage: sc_screen_capture --list-windows | --grab --target-type window|display --target-id ID --out PATH\n", stderr)
            exit(2)
        } catch {
            fputs("ScreenCaptureKit screen error: \(error.localizedDescription)\n", stderr)
            fputs("Hint: Grant 'Screen & System Audio Recording' permission in System Settings -> Privacy & Security.\n", stderr)
            exit(3)
        }
    }
}
