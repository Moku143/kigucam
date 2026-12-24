import Foundation

/// Five points on a face in photo pixels (y down). Left and right are as seen in the photo.
struct FacePoints: Equatable {
    var leftEye, rightEye, nose, mouth, chin: CGPoint
    /// How far the head is turned, in degrees. Only the size is used: which way it turns is read from the points.
    var yaw: Double?
    var pitch: Double?

    var all: [CGPoint] { [leftEye, rightEye, nose, mouth, chin] }
    var size: Double { hypot(chin.x - (leftEye.x + rightEye.x) / 2, chin.y - (leftEye.y + rightEye.y) / 2) }
}

/// Which picture of the mask to use, and where it goes:
/// x' = a·x + c·y + tx, y' = b·x + d·y + ty, from picture pixels to photo pixels, both y down.
struct Placement: Equatable {
    var view: Int
    var a, b, c, d, tx, ty: Double

    var scale: Double { hypot(a, b) }

    func apply(_ p: CGPoint) -> CGPoint {
        CGPoint(x: a * p.x + c * p.y + tx, y: b * p.x + d * p.y + ty)
    }

    /// The same move for y-up images (Core Image), as CGAffineTransform's a, b, c, d, tx, ty.
    func yUp(pictureHeight h: Double, photoHeight: Double) -> [Double] {
        [a, -b, -c, d, c * h + tx, photoHeight - d * h - ty]
    }

    /// The picture made narrower and shorter before it is placed, with one of its points staying where it is.
    func squeezed(width kx: Double, height ky: Double, around p: [Double]) -> Placement {
        Placement(view: view, a: a * kx, b: b * kx, c: c * ky, d: d * ky,
                  tx: tx + a * p[0] * (1 - kx) + c * p[1] * (1 - ky), ty: ty + b * p[0] * (1 - kx) + d * p[1] * (1 - ky))
    }
}

extension Mask {
    /// The heads are drawn far wider than a person's (about 27 cm across), but only just tall enough to hide one.
    /// So a smaller size (1 = as drawn) takes off the width, and only half as much off the height.
    static let usualSize = 0.8
    /// The size this mask is worn at until another is chosen.
    var ownSize: Double { wornSize ?? Mask.usualSize }
    /// A head turned further than this to either side, in degrees, wears no mask.
    static let widestYaw = 45.0

    /// Tries every angle, moves and scales each one onto the face, and keeps the one that lines up best.
    /// The pictures are lit from the right, so for light from the left they are used mirrored.
    /// Video passes the angle it had on (`keeping`), which then stays until the head has clearly turned.
    func place(on face: FacePoints, mirrored: Bool, size: Double = 1, keeping kept: Int? = nil) -> Placement? {
        let weight = [1.0, 1.0, 1.0, 0.8, 0.9]
        let q = face.all
        var best: (cost: Double, place: Placement)?
        for (i, view) in views.enumerated() {
            let w = view.size[0]
            var p = view.points.map { CGPoint(x: mirrored ? w - $0[0] : $0[0], y: $0[1]) }
            if mirrored { p.swapAt(0, 1) }

            let sum = weight.reduce(0, +)
            func mean(_ v: [CGPoint], _ k: KeyPath<CGPoint, Double>) -> Double { zip(v, weight).reduce(0) { $0 + $1.0[keyPath: k] * $1.1 } / sum }
            let (px, py, qx, qy) = (mean(p, \.dx), mean(p, \.dy), mean(q, \.dx), mean(q, \.dy))
            var (re, im, pp, qq) = (0.0, 0.0, 0.0, 0.0)
            for k in 0..<5 {
                let (x, y, u, v) = (p[k].dx - px, p[k].dy - py, q[k].dx - qx, q[k].dy - qy)
                re += weight[k] * (x * u + y * v)
                im += weight[k] * (x * v - y * u)
                pp += weight[k] * (x * x + y * y)
                qq += weight[k] * (u * u + v * v)
            }
            guard pp > 0, qq > 0 else { return nil }
            let (a, b) = (re / pp, im / pp)
            let miss = max(0, 1 - (re * re + im * im) / (pp * qq))        // 0 when the points line up exactly

            func off(_ angle: Double, _ seen: Double?) -> Double { seen.map { pow((abs(angle) - abs($0)) / 9, 2) } ?? 0 }
            let cost = miss / 0.0009 + off(view.yaw, face.yaw) + off(view.pitch, face.pitch)
                + pow(view.yaw / 90, 2) + pow(view.pitch / 45, 2) - (i == kept ? 0.7 : 0)
            if cost < best?.cost ?? .infinity {
                let (tx, ty) = (qx - a * px + b * py, qy - b * px - a * py)
                best = (cost, mirrored ? Placement(view: i, a: -a, b: -b, c: -b, d: a, tx: a * w + tx, ty: b * w + ty)
                                       : Placement(view: i, a: a, b: b, c: -b, d: a, tx: tx, ty: ty))
            }
        }
        guard let place = best?.place else { return nil }
        // a smaller mask stays on the chin, so the wearer's own chin never shows below it
        return place.squeezed(width: size, height: (1 + size) / 2, around: views[place.view].points[4])
    }
}

private extension CGPoint {
    var dx: Double { Double(x) }
    var dy: Double { Double(y) }
}

extension Mask {
    /// The colour of the mask's skin in linear light (red, green, blue; 1 = white), when the mask names one.
    var tone: SIMD3<Double>? {
        guard let skin, skin.count == 7, skin.hasPrefix("#"), let all = UInt32(skin.dropFirst(), radix: 16) else { return nil }
        func linear(_ byte: UInt32) -> Double {
            let v = Double(byte & 255) / 255
            return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
        }
        return SIMD3(linear(all >> 16), linear(all >> 8), linear(all))
    }
}
