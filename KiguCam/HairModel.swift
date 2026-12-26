import CoreImage
import CoreML
import CoreVideo
import Vision

/// A model's answer, one byte for every place, read on a grid laid over it: the middle of each cell, top row first.
private func cells(of answer: CVPixelBuffer, width: Int, height: Int) -> [UInt8]? {
    CVPixelBufferLockBaseAddress(answer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(answer, .readOnly) }
    guard CVPixelBufferGetPixelFormatType(answer) == kCVPixelFormatType_OneComponent8, let start = CVPixelBufferGetBaseAddress(answer) else { return nil }
    let (w, h, row) = (CVPixelBufferGetWidth(answer), CVPixelBufferGetHeight(answer), CVPixelBufferGetBytesPerRow(answer))
    let bytes = start.assumingMemoryBound(to: UInt8.self)
    var cells = [UInt8](repeating: 0, count: width * height)
    for y in 0..<height {
        let line = (2 * y + 1) * h / (2 * height) * row
        for x in 0..<width { cells[y * width + x] = bytes[line + (2 * x + 1) * w / (2 * width)] }
    }
    return cells
}

/// One head and what is round it, in cells of a grid: a square of 5.5 faces with the eyes 1.65 faces under its top
/// (the square the hair model takes its second look at). Everything that may be painted out for this head is inside it.
private func square(round face: FacePoints, width: Int, height: Int) -> (side: Int, left: Int, top: Int)? {
    let size = face.size
    let x = Double(face.leftEye.x + face.rightEye.x) / 2, y = Double(face.leftEye.y + face.rightEye.y) / 2
    guard size >= 4, size <= Double(max(width, height)), x >= 0, x < Double(width), y >= 0, y < Double(height) else { return nil }
    return (Int((5.5 * size).rounded()), Int((x - 2.75 * size).rounded()), Int((y - 1.65 * size).rounded()))
}

/// Says what in a picture of a person is clothes and what is bare skin: MediaPipe's six-class selfie model (background,
/// hair, body skin, face skin, clothes, other things worn), made into Models/People.mlpackage by Tools/peoplemodel.
/// The hair model has two words only, hair and not hair, and takes a dark collar that comes up to the chin for hair;
/// this one has a word for clothes, and clothes are never painted out.
enum PeopleModel {
    private static let side = 256
    private static let turn = NSLock()

    private static let model: MLModel? = {
        guard let package = Bundle.main.url(forResource: "Models", withExtension: nil)?.appendingPathComponent("People.mlpackage") else { return nil }
        let how = MLModelConfiguration()
        #if targetEnvironment(simulator)
        how.computeUnits = .cpuOnly
        #else
        how.computeUnits = .cpuAndGPU
        #endif
        // shortcut: made ready in the temporary folder at every launch (8 MB), keep the ready copy if launch time starts to matter
        return try? MLModel(contentsOf: MLModel.compileModel(at: package), configuration: how)
    }()

    static func getReady() { _ = model }

    /// 0...255 for every cell of a grid laid over the picture, top row first: how sure the model is of clothes there,
    /// and of bare skin. Nil when the model cannot run.
    static func parts(of picture: CIImage, width: Int, height: Int) -> (clothes: [UInt8], skin: [UInt8])? {
        guard let model, width > 0, height > 0, !picture.extent.isEmpty, !picture.extent.isInfinite else { return nil }
        var made: CVPixelBuffer?
        guard CVPixelBufferCreate(nil, side, side, kCVPixelFormatType_32BGRA, [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary, &made) == kCVReturnSuccess,
              let square = made else { return nil }
        let e = picture.extent
        let squeezed = picture.transformed(by: CGAffineTransform(translationX: -e.minX, y: -e.minY)).clampedToExtent()
            .applyingFilter("CILanczosScaleTransform", parameters: [kCIInputScaleKey: CGFloat(side) / e.height, kCIInputAspectRatioKey: e.height / e.width])
        Kigurumi.context.render(squeezed, to: square, bounds: CGRect(x: 0, y: 0, width: side, height: side), colorSpace: CGColorSpace(name: CGColorSpace.sRGB))

        turn.lock()
        defer { turn.unlock() }
        guard let asked = try? MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: square)]),
              let said = try? model.prediction(from: asked),
              let clothes = said.featureValue(for: "clothes")?.imageBufferValue, let skin = said.featureValue(for: "skin")?.imageBufferValue,
              let c = cells(of: clothes, width: width, height: height), let s = cells(of: skin, width: width, height: height) else { return nil }
        return (c, s)
    }

    /// The same for the heads that wear a mask and what is round each: nothing further away is painted out, and from
    /// near the model sees a collar better. Elsewhere both are 0.
    /// - faces: in cells of the grid
    static func parts(of picture: CIImage, width: Int, height: Int, near faces: [FacePoints]) -> (clothes: [UInt8], skin: [UInt8])? {
        guard model != nil, width > 0, height > 0, !picture.extent.isEmpty, !picture.extent.isInfinite else { return nil }
        var clothes = [UInt8](repeating: 0, count: width * height), skin = clothes
        let e = picture.extent
        let cell = CGSize(width: e.width / CGFloat(width), height: e.height / CGFloat(height))
        var seen = false
        for face in faces {
            guard let (side, left, top) = square(round: face, width: width, height: height) else { continue }
            let shown = CGRect(x: e.minX + CGFloat(left) * cell.width, y: e.maxY - CGFloat(top + side) * cell.height,
                               width: CGFloat(side) * cell.width, height: CGFloat(side) * cell.height)
            guard let part = parts(of: picture.clampedToExtent().cropped(to: shown), width: side, height: side) else { continue }
            seen = true
            for y in max(0, top)..<min(height, top + side) {
                for x in max(0, left)..<min(width, left + side) {
                    let (i, j) = (y * width + x, (y - top) * side + x - left)
                    clothes[i] = max(clothes[i], part.clothes[j])
                    skin[i] = max(skin[i], part.skin[j])
                }
            }
        }
        return seen ? (clothes, skin) : nil
    }
}

/// Says for every part of a picture whether somebody is there: Apple's own model for cutting people out of a picture
/// (Vision), on the device. What gets painted out is hair and a head, so it is always part of somebody. The hair model
/// alone takes dark clothes on a rack behind a dark-haired head for hair; this one knows they are the room.
enum PersonModel {
    /// 0...255 for every cell of a grid laid over the picture, top row first. Nil when the model cannot run.
    /// - quick: for video
    static func chance(of picture: CIImage, width: Int, height: Int, quick: Bool) -> [UInt8]? {
        guard width > 0, height > 0, !picture.extent.isEmpty, !picture.extent.isInfinite else { return nil }
        let request = VNGeneratePersonSegmentationRequest()
        request.qualityLevel = quick ? .fast : .balanced
        request.outputPixelFormat = kCVPixelFormatType_OneComponent8
        #if targetEnvironment(simulator)
        request.usesCPUOnly = true                                            // the simulator has nothing else
        #endif
        let e = picture.extent
        let whole = picture.transformed(by: CGAffineTransform(translationX: -e.minX, y: -e.minY))
        guard (try? VNImageRequestHandler(ciImage: whole, options: [:]).perform([request])) != nil,
              let answer = request.results?.first?.pixelBuffer else { return nil }
        return cells(of: answer, width: width, height: height)
    }
}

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
        return cells(of: hair, width: width, height: height)
    }

    /// The same after a second look at every head from near. Shown the whole picture, the model loses the ends of
    /// long hair here and there; shown one head and what is round it, other strands. Together they find it all:
    /// on 8 test pictures 0.4% of the hair was left after the first look alone, and 0.01% after both.
    /// - faces: the faces that wear a mask, in cells of the grid
    static func chance(of picture: CIImage, width: Int, height: Int, near faces: [FacePoints]) -> [UInt8]? {
        guard var found = chance(of: picture, width: width, height: height) else { return nil }
        let e = picture.extent
        let cell = CGSize(width: e.width / CGFloat(width), height: e.height / CGFloat(height))
        for face in faces {
            let size = face.size
            let x = Double(face.leftEye.x + face.rightEye.x) / 2, y = Double(face.leftEye.y + face.rightEye.y) / 2
            guard size >= 4, size <= Double(max(width, height)), x >= 0, x < Double(width), y >= 0, y < Double(height) else { continue }
            // a square of 5.5 faces with the eyes 1.65 faces under its top: long hair ends inside it
            let side = Int((5.5 * size).rounded()), left = Int((x - 2.75 * size).rounded()), top = Int((y - 1.65 * size).rounded())
            let shown = CGRect(x: e.minX + CGFloat(left) * cell.width, y: e.maxY - CGFloat(top + side) * cell.height,
                               width: CGFloat(side) * cell.width, height: CGFloat(side) * cell.height)
            // (beyond the picture's edge the model is shown the edge's colours)
            guard let part = chance(of: picture.clampedToExtent().cropped(to: shown), width: side, height: side) else { continue }
            for y in max(0, top)..<min(height, top + side) {
                for x in max(0, left)..<min(width, left + side) {
                    found[y * width + x] = max(found[y * width + x], part[(y - top) * side + x - left])
                }
            }
        }
        return found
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
    /// - hidden: what the masks hide of the copy (`HairPatch`), asked for only when a new patch is begun
    func patch(of picture: CIImage, rgba: [UInt8], width: Int, height: Int, faces: [FacePoints], hidden: () -> [UInt8]? = { nil }) -> HairPatch? {
        lock.lock()
        defer { lock.unlock() }
        if !isBusy {
            isBusy = true
            let before = latest?.patch, hidden = hidden()
            queue.async { [self] in
                let chance = HairModel.chance(of: picture, width: width, height: height, near: faces)
                let person = PersonModel.chance(of: picture, width: width, height: height, quick: true)
                let parts = PeopleModel.parts(of: picture, width: width, height: height, near: faces)
                queue.async { [self] in                                       // on its own, so that the camera has its frame back while the pieces are found
                    let made = chance.flatMap { HairPatch(rgba: rgba, chance: $0, person: person, clothes: parts?.clothes, skin: parts?.skin, width: width, height: height, faces: faces, hidden: hidden, before: before) }
                    lock.lock()
                    latest = made.map { ($0, DispatchTime.now().uptimeNanoseconds) }
                    isBusy = false
                    lock.unlock()
                }
            }
        }
        // an answer from before the camera was turned, or from a moment when nobody was there, is no answer
        guard let latest, latest.patch.width == width, latest.patch.height == height, DispatchTime.now().uptimeNanoseconds - latest.at < 1_000_000_000 else { return nil }
        return latest.patch
    }
}
