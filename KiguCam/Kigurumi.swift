import CoreImage
import CoreVideo
import ImageIO
import Vision

/// A photo with its faces found, ready to wear any mask. Everything runs on the device.
struct Kigurumi {
    let photo: CIImage
    /// People further back come first.
    let faces: [(points: FacePoints, light: Light)]
    /// The photo with the mask wearers' own heads painted out, hair and all: a mask is a whole head, and nothing of
    /// the head it stands for may show round it. As painted out with no mask in mind; for the one that is worn, the
    /// pieces are laid out again (`wearing`).
    let bare: CIImage
    /// What painted them out, and how many of its cells there are to a point of the photo.
    private let patch: (cells: HairPatch, scale: Double)?
    /// Where those heads were, white on black. Nil when nothing was painted out.
    let hair: CIImage?
    /// Where the wearers' own necks show as skin, white on black, and how their colour differs from that of the cheeks
    /// (`HairPatch.neckHue`). Nil when nothing told skin from the rest.
    let neck: Neck?
    typealias Neck = (shows: CIImage, hue: SIMD3<Double>)

    static let context = CIContext()

    init?(photoData: Data) throws {
        // turned upright here, so the note that says how to turn it must go, or it would be turned twice
        guard let photo = CIImage(data: photoData, options: [.applyOrientationProperty: true])?.settingProperties([:]) else { return nil }
        let seen = try Self.look(at: photo, VNImageRequestHandler(ciImage: photo, options: [:]), side: 512)
        let patch = seen.small.flatMap { small -> (cells: HairPatch, scale: Double)? in
            let heads = seen.faces.map { Wearer($0.points, $0.light) }.filter(\.isWorn).map { small.cells($0.points) }
            let parts = heads.isEmpty ? nil : PeopleModel.parts(of: photo, width: small.width, height: small.height, near: heads)
            guard !heads.isEmpty, let chance = HairModel.chance(of: photo, width: small.width, height: small.height, near: heads) else { return nil }
            return HairPatch(rgba: small.rgba, chance: chance, person: PersonModel.chance(of: photo, width: small.width, height: small.height, quick: false),
                             clothes: parts?.clothes, skin: parts?.skin, width: small.width, height: small.height, faces: heads).map { ($0, small.scale) }
        }
        let found = patch.flatMap { Self.headless(photo, $0.cells, scale: $0.scale) }
        self.photo = photo
        self.patch = patch
        faces = seen.faces.sorted { $0.points.size < $1.points.size }
        bare = found?.bare ?? photo
        hair = found?.hair
        neck = found?.neck
    }

    /// True when there are faces, but every one is turned too far to wear a mask.
    var isTurnedAway: Bool { !faces.isEmpty && !faces.contains { Wearer($0.points, $0.light).isWorn } }

    func wearing(_ mask: Mask, size: Double? = nil) -> Data? {
        var wearers = faces.map { Wearer($0.points, $0.light) }
        let size = size ?? mask.ownSize
        // What shows of the painted-out heads depends on the mask: the pieces are laid out for this one, at this size.
        var (bare, neck) = (self.bare, self.neck)
        if let patch, let hidden = Self.hidden(by: mask, on: wearers, size: size, in: photo, side: 512),
           let made = Self.headless(photo, patch.cells.hiding(hidden), scale: patch.scale) {
            (bare, neck) = (made.bare, made.neck)
        }
        return file(Self.dress(bare, neck: neck, &wearers, in: mask, size: size))
    }

    /// For testing recognition: the photo with what gets painted out shown in pink. Remove before the store release.
    func hairMarked() -> Data? {
        guard let hair else { return nil }
        let pink = CIImage(color: CIColor(red: 1, green: 0.1, blue: 0.6, alpha: 0.65)).cropped(to: photo.extent).composited(over: photo)
        return file(pink.applyingFilter("CIBlendWithMask", parameters: [kCIInputBackgroundImageKey: photo, kCIInputMaskImageKey: hair]))
    }

    private func file(_ picture: CIImage) -> Data? {
        Self.context.jpegRepresentation(of: picture.settingProperties([:]), colorSpace: photo.colorSpace ?? CGColorSpace(name: CGColorSpace.displayP3)!,
                                        options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.93])
    }

    /// One video frame with the masks on. The follower knows the faces of the frames before, which keeps the masks steady,
    /// and the watch knows what to paint over the wearers' own heads.
    static func live(_ frame: CVPixelBuffer, _ follower: inout Follower, _ watch: HairWatch, in mask: Mask, size: Double) -> CIImage {
        let picture = CIImage(cvPixelBuffer: frame)
        let seen = try? look(at: picture, VNImageRequestHandler(cvPixelBuffer: frame, options: [:]), side: 256)
        follower.see(seen?.faces ?? [])
        // a face missed for a moment keeps its mask on, so its head stays out as well
        let small = seen?.small ?? (follower.wearers.contains(where: \.isWorn) ? thumbnail(of: picture, side: 256) : nil)
        var bare = picture
        var neck: Neck?
        if let small {
            let heads = follower.wearers.filter(\.isWorn).map { small.cells($0.points) }
            let wearers = follower.wearers
            if let now = HairPatch.anchor(of: heads),
               let patch = watch.patch(of: picture, rgba: small.rgba, width: small.width, height: small.height, faces: heads,
                                       hidden: { hidden(by: mask, on: wearers, size: size, in: picture, side: 256) }) {
                // The patch was made a few frames ago: it goes where its head has gone since. (A jump is no move:
                // then somebody else has become the biggest face, and the next patch will know.)
                var moved = now - patch.anchor
                if (moved * moved).sum() > 0.25 * Float(heads.map(\.size).max() ?? 0) * Float(heads.map(\.size).max() ?? 0) { moved = .zero }
                let made = headless(picture, patch, scale: small.scale, moved: CGPoint(x: Double(moved.x) / small.scale, y: Double(moved.y) / small.scale))
                (bare, neck) = (made?.bare ?? picture, made?.neck)
            }
        }
        return dress(bare, neck: neck, &follower.wearers, in: mask, size: size)
    }

    /// Puts the mask on every wearer, people further back first, and notes on each which angle of the mask it got.
    private static func dress(_ picture: CIImage, neck: Neck?, _ wearers: inout [Wearer], in mask: Mask, size: Double) -> CIImage {
        var worn = picture
        // All the necks first, each from the picture as it came (two people close together share some of it), then the
        // heads: a mask must not be coloured by the neck of the person next to it.
        if let neck { for wearer in wearers where wearer.isWorn { worn = toned(worn, from: picture, neck: neck, for: wearer, in: mask) } }
        for i in wearers.indices where wearers[i].isWorn {
            let wearer = wearers[i]
            guard let place = mask.place(on: wearer.points, mirrored: wearer.mirrored, size: size, keeping: wearer.view),
                  let head = mask.picture(place.view) else { continue }
            wearers[i].view = place.view
            worn = lit(head, by: wearer.light, scale: place.scale)
                .transformed(by: transform(place, head: head, photo: picture))
                .composited(over: worn)
        }
        return worn.cropped(to: picture.extent)
    }

    /// The wearer's own neck in the mask's skin. Every colour of it is turned by the same amounts: the ones that turn
    /// the colour of the wearer's cheeks into the colour of the mask's face under this light, and the neck's own hue
    /// into the cheeks' on the way (a neck in the shadow of a chin is not the colour of a cheek). So the neck keeps its
    /// shape, its folds and the line where it goes into the clothes, and nothing but skin changes. Under the jaw it
    /// gets the shade a head casts: on skin only, never on a collar or the room behind.
    /// - neck: where necks show as skin, white on black, and their hue against the cheeks'
    /// - worn: the picture so far, with the necks done before this one
    private static func toned(_ worn: CIImage, from picture: CIImage, neck: Neck, for wearer: Wearer, in mask: Mask) -> CIImage {
        let light = wearer.light
        guard let tone = mask.tone, light.skin.min() > 0.002 else { return worn }
        let e = picture.extent, s = wearer.points.size
        // (a neck is hardly ever as bright as the face above it: a little is taken off, more right under the jaw)
        let want = 0.92 * tone * SIMD3(light.exposure * light.red, light.exposure, light.exposure * light.blue)
        let by = (want / (light.skin * neck.hue)).clamped(lowerBound: SIMD3(repeating: 0.25), upperBound: SIMD3(repeating: 6))   // (more would turn the camera's grain into speckles)
        var skin = picture.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: by.x, y: 0, z: 0, w: 0),
            "inputGVector": CIVector(x: 0, y: by.y, z: 0, w: 0),
            "inputBVector": CIVector(x: 0, y: 0, z: by.z, w: 0),
        ])
        // Core Image counts upwards, the face points downwards.
        let chin = CGPoint(x: e.minX + wearer.points.chin.x, y: e.maxY - wearer.points.chin.y)
        let deep = pow(0.42, 1 / 2.2)
        let shade = CIFilter(name: "CILinearGradient", parameters: [
            "inputPoint0": CIVector(x: chin.x, y: chin.y + 0.1 * s), "inputColor0": CIColor(red: deep, green: deep, blue: deep),
            "inputPoint1": CIVector(x: chin.x, y: chin.y - 0.9 * s), "inputColor1": CIColor.white,
        ])!.outputImage!
        skin = skin.applyingFilter("CIMultiplyCompositing", parameters: [kCIInputBackgroundImageKey: shade.cropped(to: e)])
        // this wearer's neck and no one else's: a soft round window under the chin
        let near = CIFilter(name: "CIRadialGradient", parameters: [
            "inputCenter": CIVector(x: chin.x, y: chin.y - 0.8 * s), "inputRadius0": 1.9 * s, "inputRadius1": 2.6 * s,
            "inputColor0": CIColor.white, "inputColor1": CIColor.black,
        ])!.outputImage!
        let mine = neck.shows.applyingFilter("CIMultiplyCompositing", parameters: [kCIInputBackgroundImageKey: near.cropped(to: e)])
        return skin.applyingFilter("CIBlendWithMask", parameters: [kCIInputBackgroundImageKey: worn, kCIInputMaskImageKey: mine]).cropped(to: e)
    }

    // MARK: - Heads

    /// Paints out what a patch covers, with real picture from beside it: every piece moved into place as it is.
    /// Nil when that cannot be done (no kernel): then the heads stay, which shows, and no blur is put in their place.
    /// - scale: cells of the patch for every point of the picture
    /// - moved: how far the head has moved since the patch was made, in points of the picture, y down
    private static func headless(_ picture: CIImage, _ patch: HairPatch, scale: Double, moved: CGPoint = .zero) -> (bare: CIImage, hair: CIImage, neck: Neck?)? {
        let e = picture.extent
        let fit = CGAffineTransform(scaleX: 1 / scale, y: 1 / scale).concatenating(CGAffineTransform(translationX: e.minX + moved.x, y: e.minY - moved.y))
        guard let cover = image(patch.cover, patch.width, 1, CGColorSpaceCreateDeviceGray(), CGImageAlphaInfo.none.rawValue),
              let fill = copied(picture, from: patch.shift, patch.width, fit, scale: scale) else { return nil }
        let hair = amounts(cover, fit).cropped(to: e)
        let bare = fill.applyingFilter("CIBlendWithMask", parameters: [kCIInputBackgroundImageKey: picture, kCIInputMaskImageKey: hair])
        let neck = patch.neck.isEmpty ? nil : image(patch.neck, patch.width, 1, CGColorSpaceCreateDeviceGray(), CGImageAlphaInfo.none.rawValue).map {
            Neck(shows: amounts($0, fit).cropped(to: e), hue: SIMD3<Double>(patch.neckHue))
        }
        return (bare.cropped(to: e), hair, neck)
    }

    /// A picture that holds amounts, not colours, laid over the photo: so it must not be colour-converted.
    /// `exact`: every point takes the amount of its own cell, nothing in between (half way between two places is a
    /// third place, and the wrong one).
    private static func amounts(_ image: CGImage, _ fit: CGAffineTransform, exact: Bool = false) -> CIImage {
        let plain = CIImage(cgImage: image, options: [.colorSpace: NSNull()])
        // (said before and after the edge is repeated outwards, so it holds whichever of the two the enlarging reads from)
        return exact ? plain.samplingNearest().clampedToExtent().samplingNearest().transformed(by: fit) : plain.clampedToExtent().transformed(by: fit)
    }

    /// The picture with every point taken from somewhere else: `shift` says for every cell how many cells across and
    /// down (a cell is 1 / scale points; `fit` lays the cells over the picture). Nil without a kernel to do it.
    static func copied(_ picture: CIImage, from shift: [SIMD2<Float>], _ width: Int, _ fit: CGAffineTransform, scale: Double) -> CIImage? {
        let e = picture.extent
        // Red says how far to the right and green how far up, as parts of the reach (-0.5...0.5, kept as 0...1).
        // Core Image keeps such a picture in half-precision numbers, which have 11 binary places, and cuts off the
        // rest. So the reach is a power of two and every move a whole number of 2048ths of it (4 points in a photo
        // of 12 megapixels, 2 in a video frame): those it keeps as they are. A move by a part of a point would
        // also blur what it moves, as reading between the points always does.
        var reach: CGFloat = 2048                                             // no cell takes its picture from further away than the picture is long
        while reach < 2 * max(e.width, e.height) { reach *= 2 }
        let step = Float(1 / scale) / Float(reach / 2048)                     // 2048ths of the reach for every cell
        // Cells count downwards, Core Image upwards.
        guard let remap, let moves = fine(shift.count, width, each: {
            SIMD3(0.5 + (step * shift[$0].x).rounded() / 2048, 0.5 - (step * shift[$0].y).rounded() / 2048, 0.5)
        }) else { return nil }
        return remap.kernel.apply(extent: e, roiCallback: { index, part in index == 0 ? e : part }, arguments: [picture.clampedToExtent(), amounts(moves, fit, exact: true), reach])
    }

    /// How much of each cell of the small copy the masks will hide, 0...255: where each mask's picture goes, how
    /// opaque it is there. Nil when nobody wears one. (As the display shows it, so a half is about 188.)
    static func hidden(by mask: Mask, on wearers: [Wearer], size: Double, in picture: CIImage, side: Double) -> [UInt8]? {
        var shapes: CIImage?
        for wearer in wearers where wearer.isWorn {
            guard let place = mask.place(on: wearer.points, mirrored: wearer.mirrored, size: size, keeping: wearer.view), let head = mask.picture(place.view) else { continue }
            // (Red, green and blue all say what alpha said, and nothing is see-through. Cut to the head's own picture:
            // a filter that makes nothing into something has no edge, and it carried the hair that touches the edge
            // of that picture on to the edge of the photo, as a streak of hidden cells.)
            let shape = head.applyingFilter("CIColorMatrix", parameters: [
                "inputRVector": CIVector(x: 0, y: 0, z: 0, w: 1), "inputGVector": CIVector(x: 0, y: 0, z: 0, w: 1),
                "inputBVector": CIVector(x: 0, y: 0, z: 0, w: 1), "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 0),
                "inputBiasVector": CIVector(x: 0, y: 0, z: 0, w: 1),
            ]).cropped(to: head.extent).transformed(by: transform(place, head: head, photo: picture))
            shapes = shapes.map { shape.applyingFilter("CIMaximumCompositing", parameters: [kCIInputBackgroundImageKey: $0]) } ?? shape
        }
        guard let shapes else { return nil }
        let small = thumbnail(of: shapes.composited(over: CIImage(color: .black)).cropped(to: picture.extent), side: side)
        return stride(from: 0, to: small.rgba.count, by: 4).map { small.rgba[$0] }
    }

    private static func image<T>(_ cells: [T], _ width: Int, _ each: Int, _ space: CGColorSpace, _ info: UInt32) -> CGImage? {
        let size = MemoryLayout<T>.size
        return CGDataProvider(data: cells.withUnsafeBufferPointer { Data(buffer: $0) } as CFData).flatMap {
            CGImage(width: width, height: cells.count / each / width, bitsPerComponent: 8 * size, bitsPerPixel: 8 * size * each, bytesPerRow: width * size * each, space: space,
                    bitmapInfo: CGBitmapInfo(rawValue: info), provider: $0, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
        }
    }

    /// 16 bits a colour: for amounts that 8 bits would round too coarsely. `each` gives red, green and blue, 0...1.
    private static func fine(_ count: Int, _ width: Int, each: (Int) -> SIMD3<Float>) -> CGImage? {
        var cells = [UInt16](repeating: 65535, count: count * 4)
        for i in 0..<count {
            // (rounded up: Core Image cuts numbers off when it takes them over, and what was a hair under the amount
            // meant would come out a whole step under it)
            let v = each(i).clamped(lowerBound: SIMD3(repeating: 0), upperBound: SIMD3(repeating: 1))
            for k in 0..<3 { cells[i * 4 + k] = UInt16((Double(v[k]) * 65535).rounded(.up)) }
        }
        return image(cells, width, 4, CGColorSpace(name: CGColorSpace.sRGB)!, CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue)
    }

    /// Takes each point of a picture from somewhere else, as a second picture says (Tools/remap). Core Image's own
    /// displacement filter cannot do this: it ignores a map that is the same everywhere. Nil when no kernel can be
    /// made; then heads are not painted out.
    static let remap: (kernel: CIKernel, isMetal: Bool)? = {
        #if targetEnvironment(simulator)
        let made = "iphonesimulator"
        #elseif os(macOS)
        let made = "macosx"
        #else
        let made = "iphoneos"
        #endif
        if let file = Bundle.main.url(forResource: "Models", withExtension: nil)?.appendingPathComponent("Remap-\(made).metallib"),
           let ready = try? Data(contentsOf: file), let kernel = try? CIKernel(functionName: "remap", fromMetalLibraryData: ready) {
            return (kernel, true)
        }
        // The same in the old kernel language. Apple has marked it as going away for years, but where it still
        // works it is better than a blur.
        let old = "kernel vec4 remap(sampler src, sampler map, float reach) { vec2 d = (sample(map, samplerCoord(map)).rg - 0.5) * reach; return sample(src, samplerTransform(src, destCoord() + d)); }"
        return CIKernel(source: old).map { ($0, false) }
    }()

    // MARK: - Faces

    private static func look(at picture: CIImage, _ handler: VNImageRequestHandler, side: Double) throws -> (faces: [(points: FacePoints, light: Light)], small: Thumbnail?) {
        let rectangles = VNDetectFaceRectanglesRequest()
        useProcessorInSimulator(rectangles)
        try handler.perform([rectangles])
        let found: [FacePoints] = try (rectangles.results ?? []).compactMap { box in
            let request = VNDetectFaceLandmarksRequest()
            request.inputFaceObservations = [box]
            useProcessorInSimulator(request)
            try handler.perform([request])
            guard let marks = request.results?.first?.landmarks else { return nil }
            return FacePoints(marks, yaw: box.yaw, pitch: box.pitch, imageSize: picture.extent.size)
        }
        guard !found.isEmpty else { return ([], nil) }
        let small = thumbnail(of: picture, side: side)
        return (found.map { ($0, small.light(on: $0)) }, small)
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

    // MARK: - Small copy for measuring light and finding hair

    private struct Thumbnail {
        let rgba: [UInt8], width: Int, height: Int, scale: Double

        /// A face of the photo in the cells of this copy.
        func cells(_ face: FacePoints) -> FacePoints {
            func s(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x * scale, y: p.y * scale) }
            return FacePoints(leftEye: s(face.leftEye), rightEye: s(face.rightEye), nose: s(face.nose), mouth: s(face.mouth), chin: s(face.chin))
        }

        func light(on face: FacePoints) -> Light { Light.measure(rgba: rgba, width: width, height: height, face: cells(face)) }
    }

    private static func thumbnail(of photo: CIImage, side: Double) -> Thumbnail {
        let scale = side / max(photo.extent.width, photo.extent.height)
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

    /// Video asks for the same few angles again and again, so they are kept decoded (about 6 MB each).
    private static let pictures: NSCache<NSURL, CIImage> = {
        let kept = NSCache<NSURL, CIImage>()
        kept.totalCostLimit = 96 << 20
        return kept
    }()

    /// One angle of the mask.
    func picture(_ view: Int) -> CIImage? {
        let url = url(of: views[view])
        if let kept = Self.pictures.object(forKey: url as NSURL) { return kept }
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary) else { return nil }
        let picture = CIImage(cgImage: image)
        Self.pictures.setObject(picture, forKey: url as NSURL, cost: image.bytesPerRow * image.height)
        return picture
    }
}
