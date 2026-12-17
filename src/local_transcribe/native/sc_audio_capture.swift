import AppKit
import AVFoundation
import CoreMedia
import Foundation
import ScreenCaptureKit

final class AudioCaptureDelegate: NSObject, SCStreamOutput, SCStreamDelegate {
    private let targetFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: 16000,
        channels: 1,
        interleaved: false
    )!
    private var converter: AVAudioConverter?
    private var sourceFormatKey: String = ""
    private let stdoutHandle = FileHandle.standardOutput

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio else { return }
        guard CMSampleBufferDataIsReady(sampleBuffer) else { return }
        guard let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer) else { return }
        guard let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(formatDesc) else { return }

        let frameCount = CMSampleBufferGetNumSamples(sampleBuffer)
        if frameCount == 0 { return }

        var asbd = asbdPtr.pointee
        let key = "\(asbd.mSampleRate)-\(asbd.mChannelsPerFrame)-\(asbd.mFormatFlags)-\(asbd.mBitsPerChannel)"
        guard let inputFormat = AVAudioFormat(streamDescription: &asbd) else { return }

        if converter == nil || key != sourceFormatKey {
            converter = AVAudioConverter(from: inputFormat, to: targetFormat)
            sourceFormatKey = key
        }
        guard let converter = converter else { return }

        guard let inputBuffer = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: AVAudioFrameCount(frameCount)) else {
            return
        }
        inputBuffer.frameLength = AVAudioFrameCount(frameCount)

        let status = CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sampleBuffer,
            at: 0,
            frameCount: Int32(frameCount),
            into: inputBuffer.mutableAudioBufferList
        )
        guard status == noErr else { return }

        let ratio = targetFormat.sampleRate / inputFormat.sampleRate
        let outCapacity = max(1, AVAudioFrameCount(ceil(Double(frameCount) * ratio)) + 16)
        guard let outputBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outCapacity) else {
            return
        }

        var provided = false
        var convError: NSError?
        converter.convert(to: outputBuffer, error: &convError) { _, outStatus in
            if provided {
                outStatus.pointee = .noDataNow
                return nil
            }
            provided = true
            outStatus.pointee = .haveData
            return inputBuffer
        }

        if let err = convError {
            fputs("Audio conversion error: \(err.localizedDescription)\n", stderr)
            return
        }
        let outFrames = Int(outputBuffer.frameLength)
        guard outFrames > 0, let channelData = outputBuffer.floatChannelData else { return }
        let data = Data(bytes: channelData[0], count: outFrames * MemoryLayout<Float>.size)
        stdoutHandle.write(data)
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        fputs("SCStream stopped with error: \(error.localizedDescription)\n", stderr)
        exit(1)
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

@MainActor
@main
struct SCAudioCapture {
    static func main() async {
        signal(SIGPIPE, SIG_IGN)
        _ = CGMainDisplayID()
        let app = NSApplication.shared
        app.setActivationPolicy(.prohibited)
        let args = parseArgs(CommandLine.arguments)
        let targetBundleID = (args["bundle-id"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let targetAppName = (args["app-name"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let targetPID = Int(args["pid"] ?? "") ?? 0
        let hasAppFilter = !targetBundleID.isEmpty || !targetAppName.isEmpty || targetPID > 0

        let sem = DispatchSemaphore(value: 0)
        var shouldExit = false

        let sigIntSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        signal(SIGINT, SIG_IGN)
        sigIntSource.setEventHandler {
            shouldExit = true
            sem.signal()
        }
        sigIntSource.resume()

        let sigTermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        signal(SIGTERM, SIG_IGN)
        sigTermSource.setEventHandler {
            shouldExit = true
            sem.signal()
        }
        sigTermSource.resume()

        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            guard let display = content.displays.first else {
                fputs("No display available for ScreenCaptureKit audio capture.\n", stderr)
                exit(2)
            }

            let filter: SCContentFilter
            if hasAppFilter {
                let matchedApps = content.applications.filter { app in
                    if !targetBundleID.isEmpty {
                        if app.bundleIdentifier == targetBundleID ||
                           app.bundleIdentifier.hasPrefix("\(targetBundleID).") {
                            return true
                        }
                    }
                    if targetPID > 0 && Int(app.processID) == targetPID {
                        return true
                    }
                    if targetBundleID.isEmpty && !targetAppName.isEmpty {
                        if app.applicationName.caseInsensitiveCompare(targetAppName) == .orderedSame {
                            return true
                        }
                    }
                    return false
                }
                guard !matchedApps.isEmpty else {
                    let desc = targetAppName.isEmpty ? (targetBundleID.isEmpty ? "PID \(targetPID)" : targetBundleID) : targetAppName
                    fputs("Selected audio app '\(desc)' is not running. Start the app or switch to All System Audio.\n", stderr)
                    exit(4)
                }
                filter = SCContentFilter(display: display, including: matchedApps, exceptingWindows: [])
            } else {
                filter = SCContentFilter(display: display, excludingWindows: [])
            }
            let config = SCStreamConfiguration()
            config.capturesAudio = true
            config.excludesCurrentProcessAudio = false
            config.sampleRate = 16000
            config.channelCount = 1
            // Minimal video frame configuration required by SCStream on macOS
            config.width = 2
            config.height = 2
            config.minimumFrameInterval = CMTime(value: 1, timescale: 1)

            let delegate = AudioCaptureDelegate()
            let stream = SCStream(filter: filter, configuration: config, delegate: delegate)
            let audioQueue = DispatchQueue(label: "local.transcribe.scaudio", qos: .userInteractive)
            try stream.addStreamOutput(delegate, type: .audio, sampleHandlerQueue: audioQueue)
            try await stream.startCapture()

            fputs("READY\n", stderr)
            fflush(stderr)

            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                DispatchQueue.global().async {
                    sem.wait()
                    continuation.resume()
                }
            }

            if shouldExit {
                try? await stream.stopCapture()
            }
        } catch {
            fputs("ScreenCaptureKit failed: \(error.localizedDescription)\n", stderr)
            fputs("Hint: Grant 'Screen & System Audio Recording' permission in System Settings -> Privacy & Security.\n", stderr)
            exit(3)
        }
    }
}
