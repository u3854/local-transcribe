import Foundation

struct LaunchConfig: Decodable {
    let python_executable: String
    let project_root: String
    let log_file: String
    let pid_file: String
    let args: [String]
    let env: [String: String]
}

@main
struct ServerAppLauncher {
    static func main() {
        let argv = CommandLine.arguments
        guard argv.count >= 2 else {
            fputs("Usage: LocalTranscribeServer <launch-config.json>\n", stderr)
            exit(2)
        }

        let configPath = argv[1]
        let configURL = URL(fileURLWithPath: configPath)
        guard let data = try? Data(contentsOf: configURL),
              let cfg = try? JSONDecoder().decode(LaunchConfig.self, from: data) else {
            fputs("Failed to read launch config at \(configPath)\n", stderr)
            exit(2)
        }

        let logURL = URL(fileURLWithPath: cfg.log_file)
        let logDir = logURL.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: cfg.log_file, contents: nil)
        guard let logHandle = try? FileHandle(forWritingTo: logURL) else {
            fputs("Cannot open log file at \(cfg.log_file)\n", stderr)
            exit(3)
        }
        try? logHandle.truncate(atOffset: 0)

        let child = Process()
        child.executableURL = URL(fileURLWithPath: cfg.python_executable)
        child.arguments = cfg.args
        child.currentDirectoryURL = URL(fileURLWithPath: cfg.project_root)

        var mergedEnv = ProcessInfo.processInfo.environment
        for (k, v) in cfg.env {
            mergedEnv[k] = v
        }
        child.environment = mergedEnv
        child.standardOutput = logHandle
        child.standardError = logHandle

        let pidURL = URL(fileURLWithPath: cfg.pid_file)
        let myPid = ProcessInfo.processInfo.processIdentifier

        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)

        let sigIntSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
        sigIntSource.setEventHandler {
            if child.isRunning { child.terminate() }
        }
        sigIntSource.resume()

        let sigTermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
        sigTermSource.setEventHandler {
            if child.isRunning { child.terminate() }
        }
        sigTermSource.resume()

        do {
            try child.run()
            let pidInfo = "\(myPid)\n\(child.processIdentifier)\n"
            try? pidInfo.write(to: pidURL, atomically: true, encoding: .utf8)
            child.waitUntilExit()
        } catch {
            let msg = "Failed to start Python server: \(error.localizedDescription)\n"
            if let errData = msg.data(using: .utf8) {
                try? logHandle.write(contentsOf: errData)
            }
            try? FileManager.default.removeItem(at: pidURL)
            exit(4)
        }

        try? FileManager.default.removeItem(at: pidURL)
        try? logHandle.close()
        exit(child.terminationStatus)
    }
}
