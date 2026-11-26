// fgmask <image> <outdir>   (also: normalize, cutout subcommands; see usage)
// Runs Apple Vision foreground instance segmentation and writes one
// single-channel PNG mask (0/255, original resolution) per instance as
// <outdir>/instance_<n>.png, then prints JSON describing the instances.
import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers
import Vision

struct Instance: Encodable {
    let id: Int
    let area: Int
    let bbox: [Int]       // x, y, w, h in pixels (top-left origin)
    let centroid: [Double] // x, y in pixels
    let path: String
}

struct Output: Encodable {
    let instances: [Instance]
    let width: Int
    let height: Int
}

func fail(_ message: String, code: Int32 = 1) -> Never {
    FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
    exit(code)
}

func loadOriented(_ url: URL, maxPixel: Int = 100_000) -> CGImage {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        fail("error: cannot open image \(url.path)")
    }
    // Apply EXIF orientation so pixels line up with what a browser shows.
    let opts: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceThumbnailMaxPixelSize: maxPixel,
    ]
    guard let img = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)
        ?? CGImageSourceCreateImageAtIndex(src, 0, nil)
    else {
        fail("error: cannot decode image \(url.path)")
    }
    return img
}

func writePNG(_ img: CGImage, to url: URL) {
    try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        fail("error: cannot write \(url.path)")
    }
    CGImageDestinationAddImage(dest, img, nil)
    guard CGImageDestinationFinalize(dest) else { fail("error: cannot finalize \(url.path)") }
}

func rgba(_ img: CGImage, whiteBackground: Bool = false) -> (data: [UInt8], w: Int, h: Int) {
    let w = img.width, h = img.height
    var data = [UInt8](repeating: 0, count: w * h * 4)
    let ctx = CGContext(data: &data, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                        space: CGColorSpaceCreateDeviceRGB(),
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    if whiteBackground {
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
    }
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
    return (data, w, h)
}

func gray(_ img: CGImage, w: Int, h: Int) -> [UInt8] {
    var data = [UInt8](repeating: 0, count: w * h)
    let ctx = CGContext(data: &data, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                        space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
    ctx.interpolationQuality = .none
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
    return data
}

func makeImage(_ data: [UInt8], w: Int, h: Int) -> CGImage {
    let provider = CGDataProvider(data: Data(data) as CFData)!
    return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                   space: CGColorSpaceCreateDeviceRGB(),
                   bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                   provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)!
}

func printJSON<T: Encodable>(_ value: T) {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    FileHandle.standardOutput.write(try! encoder.encode(value))
    FileHandle.standardOutput.write("\n".data(using: .utf8)!)
}

struct NormalizeOut: Encodable { let out_path: String; let width: Int; let height: Int }
struct CutoutOut: Encodable { let out_path: String; let bbox: [Int] }

// fgmask normalize <in> <out.png> [maxpx] [white]: bake EXIF orientation, decode HEIC etc,
// cap the long edge, optionally flatten transparency onto white.
func normalize(_ a: [String]) -> Never {
    guard a.count >= 2 else { fail("usage: fgmask normalize <in> <out.png> [maxpx] [white]", code: 64) }
    let maxpx = a.count >= 3 ? Int(a[2]) ?? 100_000 : 100_000
    let img = loadOriented(URL(fileURLWithPath: a[0]), maxPixel: maxpx)
    // Redraw into RGBA8 so downstream (PIL etc) sees a plain PNG.
    let px = rgba(img, whiteBackground: a.count >= 4 && a[3] == "white")
    let out = URL(fileURLWithPath: a[1])
    writePNG(makeImage(px.data, w: px.w, h: px.h), to: out)
    printJSON(NormalizeOut(out_path: out.path, width: px.w, height: px.h))
    exit(0)
}

// fgmask cutout <image> <mask.png> <out.png> [padfrac]: RGBA cut-out cropped to the mask bbox (+padding).
func cutout(_ a: [String]) -> Never {
    guard a.count >= 3 else { fail("usage: fgmask cutout <image> <mask> <out.png> [padfrac]", code: 64) }
    let pad = a.count >= 4 ? Double(a[3]) ?? 0.08 : 0.08
    let img = loadOriented(URL(fileURLWithPath: a[0]))
    let maskImg = loadOriented(URL(fileURLWithPath: a[1]))
    let px = rgba(img)
    let w = px.w, h = px.h
    let m = gray(maskImg, w: w, h: h)
    var minX = w, minY = h, maxX = -1, maxY = -1
    for y in 0..<h { for x in 0..<w where m[y * w + x] >= 128 {
        if x < minX { minX = x }; if x > maxX { maxX = x }
        if y < minY { minY = y }; if y > maxY { maxY = y }
    } }
    if maxX < 0 { fail("error: mask is empty", code: 2) }
    let bw = maxX - minX + 1, bh = maxY - minY + 1
    let side = Int(Double(max(bw, bh)) * (1 + 2 * pad))
    let cx = minX + bw / 2, cy = minY + bh / 2
    let ox = cx - side / 2, oy = cy - side / 2
    var out = [UInt8](repeating: 0, count: side * side * 4)
    for y in 0..<side {
        let sy = oy + y
        if sy < 0 || sy >= h { continue }
        for x in 0..<side {
            let sx = ox + x
            if sx < 0 || sx >= w { continue }
            let mv = Int(m[sy * w + sx])
            if mv == 0 { continue }
            let si = (sy * w + sx) * 4, di = (y * side + x) * 4
            // premultiplied: scale rgb by mask alpha
            out[di] = UInt8(Int(px.data[si]) * mv / 255)
            out[di + 1] = UInt8(Int(px.data[si + 1]) * mv / 255)
            out[di + 2] = UInt8(Int(px.data[si + 2]) * mv / 255)
            out[di + 3] = UInt8(mv)
        }
    }
    let outURL = URL(fileURLWithPath: a[2])
    writePNG(makeImage(out, w: side, h: side), to: outURL)
    printJSON(CutoutOut(out_path: outURL.path, bbox: [minX, minY, bw, bh]))
    exit(0)
}

let args = CommandLine.arguments
if args.count >= 2 && args[1] == "normalize" { normalize(Array(args.dropFirst(2))) }
if args.count >= 2 && args[1] == "cutout" { cutout(Array(args.dropFirst(2))) }
guard args.count == 3 else {
    fail("usage: fgmask <image> <outdir> | fgmask normalize <in> <out.png> [maxpx] [white] | fgmask cutout <image> <mask> <out.png> [padfrac]", code: 64)
}
let imageURL = URL(fileURLWithPath: args[1])
let outDir = URL(fileURLWithPath: args[2], isDirectory: true)
let cgImage = loadOriented(imageURL)
let width = cgImage.width
let height = cgImage.height

do {
    try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
} catch {
    fail("error: cannot create outdir: \(error)")
}

let request = VNGenerateForegroundInstanceMaskRequest()
let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
} catch {
    fail("error: vision request failed: \(error)")
}

guard let observation = request.results?.first, !observation.allInstances.isEmpty else {
    fail("error: no foreground object found", code: 2)
}

func writeMask(_ buffer: CVPixelBuffer, to url: URL) throws -> (area: Int, bbox: [Int], centroid: [Double]) {
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    let w = CVPixelBufferGetWidth(buffer)
    let h = CVPixelBufferGetHeight(buffer)
    let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
    let format = CVPixelBufferGetPixelFormatType(buffer)
    guard let base = CVPixelBufferGetBaseAddress(buffer) else {
        throw NSError(domain: "fgmask", code: 1, userInfo: [NSLocalizedDescriptionKey: "no base address"])
    }
    var out = [UInt8](repeating: 0, count: w * h)
    var area = 0
    var sx = 0.0, sy = 0.0
    var minX = w, minY = h, maxX = -1, maxY = -1
    for y in 0..<h {
        let row = base.advanced(by: y * rowBytes)
        for x in 0..<w {
            let v: Float
            switch format {
            case kCVPixelFormatType_OneComponent32Float:
                v = row.assumingMemoryBound(to: Float32.self)[x]
            case kCVPixelFormatType_OneComponent16Half:
                v = Float(row.assumingMemoryBound(to: Float16.self)[x])
            default:
                v = Float(row.assumingMemoryBound(to: UInt8.self)[x]) / 255
            }
            if v >= 0.5 {
                out[y * w + x] = 255
                area += 1
                sx += Double(x); sy += Double(y)
                if x < minX { minX = x }
                if y < minY { minY = y }
                if x > maxX { maxX = x }
                if y > maxY { maxY = y }
            }
        }
    }
    let provider = CGDataProvider(data: Data(out) as CFData)!
    guard let img = CGImage(
        width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w,
        space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    else {
        throw NSError(domain: "fgmask", code: 2, userInfo: [NSLocalizedDescriptionKey: "cannot build mask image"])
    }
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw NSError(domain: "fgmask", code: 3, userInfo: [NSLocalizedDescriptionKey: "cannot write \(url.path)"])
    }
    CGImageDestinationAddImage(dest, img, nil)
    guard CGImageDestinationFinalize(dest) else {
        throw NSError(domain: "fgmask", code: 4, userInfo: [NSLocalizedDescriptionKey: "cannot finalize \(url.path)"])
    }
    let bbox = area > 0 ? [minX, minY, maxX - minX + 1, maxY - minY + 1] : [0, 0, 0, 0]
    let centroid = area > 0 ? [sx / Double(area), sy / Double(area)] : [0, 0]
    return (area, bbox, centroid)
}

var instances: [Instance] = []
for idx in observation.allInstances.sorted() {
    do {
        // Mask scaled to the original image resolution.
        let buffer = try observation.generateScaledMaskForImage(forInstances: IndexSet(integer: idx), from: handler)
        let url = outDir.appendingPathComponent("instance_\(idx).png")
        let stats = try writeMask(buffer, to: url)
        if stats.area == 0 { continue }
        instances.append(Instance(id: idx, area: stats.area, bbox: stats.bbox, centroid: stats.centroid, path: url.path))
    } catch {
        fail("error: failed to write mask for instance \(idx): \(error)")
    }
}

if instances.isEmpty {
    fail("error: no foreground object found", code: 2)
}

printJSON(Output(instances: instances, width: width, height: height))
