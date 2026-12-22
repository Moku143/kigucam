// Temporary: finds out what Core Image's displacement filter does with its second picture.
import CoreImage
import Foundation

setvbuf(stdout, nil, _IONBF, 0)
let context = CIContext()
print("OS", ProcessInfo.processInfo.operatingSystemVersionString)
if let f = CIFilter(name: "CIDisplacementDistortion") { print("inputs", f.inputKeys, f.attributes.filter { $0.key.hasPrefix("input") }) }

func image<T>(_ cells: [T], _ width: Int, _ each: Int, _ space: CGColorSpace, _ info: UInt32) -> CIImage {
    let size = MemoryLayout<T>.size
    guard let provider = CGDataProvider(data: cells.withUnsafeBufferPointer { Data(buffer: $0) } as CFData),
          let made = CGImage(width: width, height: cells.count / each / width, bitsPerComponent: 8 * size, bitsPerPixel: 8 * size * each, bytesPerRow: width * size * each, space: space,
                             bitmapInfo: CGBitmapInfo(rawValue: info), provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent) else {
        print("NO IMAGE for", T.self, "x", each, "info", info)
        return CIImage(color: CIColor(red: 0.5, green: 0.5, blue: 0.5)).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64))
    }
    return CIImage(cgImage: made, options: [.colorSpace: NSNull()])
}
let rgb = CGColorSpace(name: CGColorSpace.sRGB)!
// a picture that says where each point is: red = 4 x, green = 4 y (y counted from the top row of the data)
var where8 = [UInt8]()
for y in 0..<64 { for x in 0..<64 { where8 += [UInt8(x * 4), UInt8(y * 4), 0, 255] } }
let ramp = image(where8, 64, 4, rgb, CGImageAlphaInfo.noneSkipLast.rawValue)

func seen(_ picture: CIImage, at x: Int = 32, _ y: Int = 32) -> [Double] {
    var px = [UInt8](repeating: 0, count: 4)
    context.render(picture, toBitmap: &px, rowBytes: 4, bounds: CGRect(x: x, y: y, width: 1, height: 1), format: .RGBA8, colorSpace: nil)
    return [Double(px[0]) / 4, Double(px[1]) / 4, Double(px[2]), Double(px[3])]
}
print("ramp itself at (32, 32):", seen(ramp), "at (10, 5):", seen(ramp, at: 10, 5))

func map8(_ r: UInt8, _ g: UInt8, _ b: UInt8, _ a: UInt8 = 255, alpha: CGImageAlphaInfo = .noneSkipLast) -> CIImage {
    var cells = [UInt8]()
    for _ in 0..<64 * 64 { cells += [r, g, b, a] }
    return image(cells, 64, 4, rgb, alpha.rawValue)
}
func map16(_ r: UInt16, _ g: UInt16, _ b: UInt16, info: UInt32 = CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue) -> CIImage {
    var cells = [UInt16]()
    for _ in 0..<64 * 64 { cells += [r, g, b, 65535] }
    return image(cells, 64, 4, rgb, info)
}
func mapFloat(_ r: Float, _ g: Float, _ b: Float) -> CIImage {
    var cells = [Float]()
    for _ in 0..<64 * 64 { cells += [r, g, b, 1] }
    return image(cells, 64, 4, rgb, CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Little.rawValue | CGBitmapInfo.floatComponents.rawValue)
}
func moved(_ map: CIImage, scale: Double, clamp: Bool = true) -> CIImage {
    (clamp ? ramp.clampedToExtent() : ramp).applyingFilter("CIDisplacementDistortion", parameters: ["inputDisplacementImage": clamp ? map.clampedToExtent() : map, kCIInputScaleKey: scale])
}
for (name, map) in [("8 bit r191 g128 b128", map8(191, 128, 128)), ("8 bit r128 g191 b128", map8(128, 191, 128)), ("8 bit r128 g128 b191", map8(128, 128, 191)),
                    ("8 bit grey 191", map8(191, 191, 191)), ("8 bit grey 128", map8(128, 128, 128)), ("8 bit grey 64", map8(64, 64, 64)), ("8 bit r64 g128 b128", map8(64, 128, 128)),
                    ("8 bit r255 g0 b0", map8(255, 0, 0)), ("8 bit r0 g0 b0", map8(0, 0, 0)), ("8 bit white", map8(255, 255, 255)),
                    ("8 bit r191 g128 b128 alpha last", map8(191, 128, 128, 255, alpha: .premultipliedLast)),
                    ("16 bit r36864 g32768 b32768", map16(36864, 32768, 32768)), ("16 bit grey 36864", map16(36864, 36864, 36864)),
                    ("16 bit premultiplied last", map16(36864, 32768, 32768, info: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue)),
                    ("16 bit no byte order", map16(36864, 32768, 32768, info: CGImageAlphaInfo.noneSkipLast.rawValue)),
                    ("float r0.5625 g0.5 b0.5", mapFloat(0.5625, 0.5, 0.5)), ("float r0.75", mapFloat(0.75, 0.5, 0.5)), ("float r1.5", mapFloat(1.5, 0.5, 0.5))] {
    for scale in [64.0, 16.0] {
        let s = seen(moved(map, scale: scale))
        print(name, "scale", scale, "-> taken from x", s[0], "y(data row)", s[1], "  moved by", s[0] - 32, s[1] - seen(ramp)[1])
    }
}
print("not clamped, r191:", seen(moved(map8(191, 128, 128), scale: 64, clamp: false)))
print("default scale, grey 191:", seen(ramp.clampedToExtent().applyingFilter("CIDisplacementDistortion", parameters: ["inputDisplacementImage": map8(191, 191, 191).clampedToExtent()])))

// the old kernel language, in case the filter cannot do it
let source = "kernel vec4 remap(sampler src, sampler map, float reach) { vec2 d = (sample(map, samplerCoord(map)).rg - 0.5) * reach; return sample(src, samplerTransform(src, destCoord() + d)); }"
if let kernel = CIKernel(source: source) {
    let out = kernel.apply(extent: ramp.extent, roiCallback: { index, rect in index == 0 ? rect.insetBy(dx: -64, dy: -64) : rect }, arguments: [ramp.clampedToExtent(), map8(191, 128, 128).clampedToExtent(), 64.0])
    print("old kernel language works:", out.map { seen($0) } ?? [])
} else {
    print("old kernel language: not available")
}

// the same as a Metal kernel, made ready beforehand (the supported way)
for name in ["default.metallib"] {
    do {
        let kernel = try CIKernel(functionName: "remap", fromMetalLibraryData: Data(contentsOf: URL(fileURLWithPath: name)))
        let out = kernel.apply(extent: ramp.extent, roiCallback: { index, rect in index == 0 ? rect.insetBy(dx: -64, dy: -64) : rect }, arguments: [ramp.clampedToExtent(), map8(191, 128, 128).clampedToExtent(), 64.0])
        print("Metal kernel \(name) works:", out.map { seen($0) } ?? [])
    } catch {
        print("Metal kernel \(name): \(error)")
    }
}
