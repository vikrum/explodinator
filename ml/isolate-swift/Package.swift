// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "fgmask",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "fgmask",
            path: "Sources/fgmask"
        )
    ]
)
