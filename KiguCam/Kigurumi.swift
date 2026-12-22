import CoreImage
import ImageIO
import Vision

/// A photo with its faces found, ready to wear any mask. Everything runs on the device.
struct Kigurumi {
    let photo: CIImage
    let faces: [(points: FacePoints, light: Light)]

    private static let context = CIContext()

    init?(photoData: Data) throws {
        // turned upright here, so the note that says how to turn it must go, or it would be turned twice
        guard let photo = CIImage(data: photoData, options: [.applyOrientationProperty: true])?.settingProperties([:]) else { return nil }
        self.photo = photo
        let small = Self.thumbnail(of: photo)
        faces = try Self.findFaces(in: photo)
            .sorted { $0.size < $1.size }                     // people further back first, so nearer masks cover them
            .map { ($0, small.light(on: $0)) }
    }

    func wearing(_ mask: Mask) -> Data? {
        let worn = faces.reduce(photo) { picture, face in
            guard let place = mask.place(on: face.points, mirrored: face.light.fromLeft),
                  let head = CIImage(contentsOf: mask.url(of: mask.views[place.view])) else { return picture }
            return Self.lit(head, by: face.light, scale: place.scale)
                .transformed(by: Self.transform(place, head: head, photo: photo))
                .composited(over: picture)
        }.cropped(to: photo.extent).settingProperties([:])
        return Self.context.jpegRepresentation(of: worn, colorSpace: photo.colorSpace ?? CGColorSpace(name: CGColorSpace.displayP3)!,
                                               options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.93])
    }

    // MARK: - Faces

    private static func findFaces(in photo: CIImage) throws -> [FacePoints] {
        let handler = VNImageRequestHandler(ciImage: photo, options: [:])
        let rectangles = VNDetectFaceRectanglesRequest()
        useProcessorInSimulator(rectangles)
        try handler.perform([rectangles])
        return try (rectangles.results ?? []).compactMap { box in
            let request = VNDetectFaceLandmarksRequest()
            request.inputFaceObservations = [box]
            useProcessorInSimulator(request)
            try handler.perform([request])
            guard let marks = request.results?.first?.landmarks else { return nil }
            return FacePoints(marks, yaw: box.yaw, pitch: box.pitch, imageSize: photo.extent.size)
        }
    }

    /// The simulator has no Neural Engine and Vision fails there without this. It still puts the points in the wrong
    /// place there (an Apple bug), so Tools/maccheck checks them on a Mac, where Vision works as on an iPhone.
    private static func useProcessorInSimulator(_ request: VNRequest) {
        #if targetEnvironment(simulator)
        request.usesCPUOnly = true
        #endif
    }

    // MARK: - Light and position

    private static func lit(_ head: CIImage, by light: Light, scale: Double) -> CIImage {
        let e = light.exposure
        var head = head.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: e * light.red, y: 0, z: 0, w: 0),
            "inputGVector": CIVector(x: 0, y: e, z: 0, w: 0),
            "inputBVector": CIVector(x: 0, y: 0, z: e * light.blue, w: 0),
        ])
        if light.falloff > 0 {                                // the pictures are lit from the right
            let dark = pow(exp(-light.falloff), 1 / 2.2)
            let shade = CIFilter(name: "CILinearGradient", parameters: [
                "inputPoint0": CIVector(x: head.extent.minX, y: 0), "inputColor0": CIColor(red: dark, green: dark, blue: dark),
                "inputPoint1": CIVector(x: head.extent.maxX, y: 0), "inputColor1": CIColor.white,
            ])!.outputImage!
            head = head.applyingFilter("CIMultiplyCompositing", parameters: [kCIInputBackgroundImageKey: shade.cropped(to: head.extent)])
        }
        // Small faces: shrink with a proper filter first, so the hair does not sparkle.
        let shrink = min(1, scale)
        guard shrink < 0.7 else { return head }
        return head.applyingFilter("CILanczosScaleTransform", parameters: [kCIInputScaleKey: shrink])
            .transformed(by: CGAffineTransform(scaleX: 1 / shrink, y: 1 / shrink))
    }

    private static func transform(_ place: Placement, head: CIImage, photo: CIImage) -> CGAffineTransform {
        let m = place.yUp(pictureHeight: head.extent.height, photoHeight: photo.extent.height)
        return CGAffineTransform(a: m[0], b: m[1], c: m[2], d: m[3], tx: m[4], ty: m[5])
    }

    // MARK: - Small copy for measuring light

    private struct Thumbnail {
        let rgba: [UInt8], width: Int, height: Int, scale: Double

        func light(on face: FacePoints) -> Light {
            func s(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x * scale, y: p.y * scale) }
            return Light.measure(rgba: rgba, width: width, height: height,
                                 face: FacePoints(leftEye: s(face.leftEye), rightEye: s(face.rightEye), nose: s(face.nose), mouth: s(face.mouth), chin: s(face.chin)))
        }
    }

    private static func thumbnail(of photo: CIImage) -> Thumbnail {
        let scale = 512 / max(photo.extent.width, photo.extent.height)
        let small = photo.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let area = CGRect(x: 0, y: 0, width: max(1, Int(small.extent.width)), height: max(1, Int(small.extent.height)))
        let (width, height) = (Int(area.width), Int(area.height))
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        if let picture = context.createCGImage(small, from: area) {
            rgba.withUnsafeMutableBytes { memory in                // a bitmap context keeps the top row first
                CGContext(data: memory.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                          space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)?
                    .draw(picture, in: area)
            }
        }
        return Thumbnail(rgba: rgba, width: width, height: height, scale: scale)
    }
}

private extension FacePoints {
    /// Vision gives points with y up; everything here is y down.
    init?(_ marks: VNFaceLandmarks2D, yaw: NSNumber?, pitch: NSNumber?, imageSize size: CGSize) {
        func points(_ region: VNFaceLandmarkRegion2D?) -> [CGPoint] {
            (region?.pointsInImage(imageSize: size) ?? []).map { CGPoint(x: $0.x, y: size.height - $0.y) }
        }
        func middle(_ p: [CGPoint]) -> CGPoint? {
            p.isEmpty ? nil : CGPoint(x: p.map(\.x).reduce(0, +) / CGFloat(p.count), y: p.map(\.y).reduce(0, +) / CGFloat(p.count))
        }
        guard let one = middle(points(marks.leftEye)), let other = middle(points(marks.rightEye)), let mouth = middle(points(marks.outerLips)) else { return nil }
        // "Down" on this face runs from between the eyes to the mouth, whatever way the head is tilted.
        let down = CGPoint(x: mouth.x - (one.x + other.x) / 2, y: mouth.y - (one.y + other.y) / 2)
        func depth(_ p: CGPoint) -> CGFloat { p.x * down.x + p.y * down.y }
        func side(_ p: CGPoint) -> CGFloat { p.x * down.y - p.y * down.x }
        let nose = points(marks.nose).sorted { depth($0) > depth($1) }
        guard let base = middle(Array(nose.prefix(2))), let chin = points(marks.faceContour).max(by: { depth($0) < depth($1) }) else { return nil }
        let (left, right) = side(one) < side(other) ? (one, other) : (other, one)
        func degrees(_ n: NSNumber?) -> Double? { n.map { $0.doubleValue * 180 / .pi } }
        self.init(leftEye: left, rightEye: right, nose: base, mouth: mouth, chin: chin, yaw: degrees(yaw), pitch: degrees(pitch))
    }
}

extension Mask {
    private static let folder = Bundle.main.url(forResource: "Masks", withExtension: nil)!

    static let all: [Mask] = {
        do { return try load(from: folder) } catch { fatalError("Masks are missing from the app: \(error)") }
    }()

    func url(of view: View) -> URL { url(view.file) }
    func url(_ file: String) -> URL { Self.folder.appendingPathComponent(id).appendingPathComponent(file) }
}
