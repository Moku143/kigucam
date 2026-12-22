import CoreImage
import CoreML
import CoreVideo

/// Says for every part of a picture how sure it is that hair is there. Runs on the device.
/// The model is MediaPipe's hair model (Apache License 2.0), turned into Models/Hair.mlpackage by Tools/hairmodel.
enum HairModel {
    private static let side = 512
    private static let turn = NSLock()                                        // Core ML answers one question at a time

    private static let model: MLModel? = {
        guard let package = Bundle.main.url(forResource: "Models", withExtension: nil)?.appendingPathComponent("Hair.mlpackage") else { return nil }
        let how = MLModelConfiguration()
        #if targetEnvironment(simulator)
        how.computeUnits = .cpuOnly                                           // the simulator has nothing else
        #else
        how.computeUnits = .cpuAndGPU                                         // the Neural Engine takes seconds to get ready, and this model is small
        #endif
        // shortcut: made ready in the temporary folder at every launch (0.6 MB), keep the ready copy if launch time starts to matter
        return try? MLModel(contentsOf: MLModel.compileModel(at: package), configuration: how)
    }()

    /// Loading takes a moment the first time. Asked for early, it does not hold up the first camera frames.
    static func getReady() { _ = model }

    /// 0...255 for every cell of a grid laid over the picture, top row first. Nil when the model cannot run.
    static func chance(of picture: CIImage, width: Int, height: Int) -> [UInt8]? {
        guard let model, width > 0, height > 0, !picture.extent.isEmpty, !picture.extent.isInfinite else { return nil }
        var made: CVPixelBuffer?
        guard CVPixelBufferCreate(nil, side, side, kCVPixelFormatType_32BGRA, [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary, &made) == kCVReturnSuccess,
              let square = made else { return nil }
        // the whole picture squeezed into a square, which is how MediaPipe feeds this model
        let e = picture.extent
        let squeezed = picture.transformed(by: CGAffineTransform(translationX: -e.minX, y: -e.minY)).clampedToExtent()
            .applyingFilter("CILanczosScaleTransform", parameters: [kCIInputScaleKey: CGFloat(side) / e.height, kCIInputAspectRatioKey: e.height / e.width])
        Kigurumi.context.render(squeezed, to: square, bounds: CGRect(x: 0, y: 0, width: side, height: side), colorSpace: CGColorSpace(name: CGColorSpace.sRGB))

        turn.lock()
        defer { turn.unlock() }
        guard let asked = try? MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: square)]),
              let hair = try? model.prediction(from: asked).featureValue(for: "hair")?.imageBufferValue else { return nil }
        CVPixelBufferLockBaseAddress(hair, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(hair, .readOnly) }
        guard CVPixelBufferGetPixelFormatType(hair) == kCVPixelFormatType_OneComponent8, let start = CVPixelBufferGetBaseAddress(hair) else { return nil }
        let (w, h, row) = (CVPixelBufferGetWidth(hair), CVPixelBufferGetHeight(hair), CVPixelBufferGetBytesPerRow(hair))
        let bytes = start.assumingMemoryBound(to: UInt8.self)
        var chance = [UInt8](repeating: 0, count: width * height)
        for y in 0..<height {
            let line = (2 * y + 1) * h / (2 * height) * row                   // the middle of each cell
            for x in 0..<width { chance[y * width + x] = bytes[line + (2 * x + 1) * w / (2 * width)] }
        }
        return chance
    }
}

/// Video: what to paint over the wearers' heads is worked out in its own time on its own queue, and every frame takes
/// the latest answer. Waiting for it in every frame would leave a few frames a second; an answer a few frames old is
/// moved along with the head, and the painted area has a margin.
final class HairWatch {
    private let queue = DispatchQueue(label: "hair", qos: .userInitiated)
    private let lock = NSLock()
    private var latest: (patch: HairPatch, at: UInt64)?
    private var isBusy = false

    /// - rgba: a small copy of the picture, 4 bytes a cell
    /// - faces: the faces that wear a mask, in cells of the copy
    func patch(of picture: CIImage, rgba: [UInt8], width: Int, height: Int, faces: [FacePoints]) -> HairPatch? {
        lock.lock()
        defer { lock.unlock() }
        if !isBusy {
            isBusy = true
            let before = latest?.patch
            queue.async { [self] in
                let made = HairModel.chance(of: picture, width: width, height: height).flatMap {
                    HairPatch(rgba: rgba, chance: $0, width: width, height: height, faces: faces, before: before)
                }
                lock.lock()
                latest = made.map { ($0, DispatchTime.now().uptimeNanoseconds) }
                isBusy = false
                lock.unlock()
            }
        }
        // an answer from before the camera was turned, or from a moment when nobody was there, is no answer
        guard let latest, latest.patch.width == width, latest.patch.height == height, DispatchTime.now().uptimeNanoseconds - latest.at < 1_000_000_000 else { return nil }
        return latest.patch
    }
}
