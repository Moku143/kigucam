import Foundation

/// A face that wears a mask: where it is, how it is lit, and which picture of the mask it has on.
struct Wearer: Equatable {
    var points: FacePoints
    var light: Light
    /// The pictures are lit from the right, so under clear light from the left they are used mirrored.
    var mirrored: Bool
    /// False while the head is turned further than a mask can follow.
    var isWorn: Bool
    /// The picture in use. Video keeps it until the head has clearly turned, so it does not flip back and forth.
    var view: Int?
    /// Video frames in a row without this face.
    fileprivate var missed = 0

    /// A face as first seen, in a photo or in video.
    init(_ points: FacePoints, _ light: Light) {
        self.points = points
        self.light = light
        mirrored = light.fromLeft && light.falloff > 0
        isWorn = abs(points.yaw ?? 0) <= Mask.widestYaw
    }

    /// The same face one video frame later.
    fileprivate func moved(to seen: FacePoints, _ lit: Light) -> Wearer {
        var next = self
        next.missed = 0
        // trembling points are smoothed away; a real move is followed at once
        let step = zip(points.all, seen.all).reduce(0.0) { $0 + Double(hypot($1.1.x - $1.0.x, $1.1.y - $1.0.y)) } / 5 / seen.size
        next.points = points.moved(min(1, max(0.25, step / 0.04)), towards: seen)
        // only clear light from the other side turns the mask around, and brightness changes gently
        if lit.falloff > 0.08 { next.mirrored = lit.fromLeft }
        let part = 0.15
        next.light.exposure += part * (lit.exposure - light.exposure)
        next.light.red += part * (lit.red - light.red)
        next.light.blue += part * (lit.blue - light.blue)
        if lit.skin.max() > 0 { next.light.skin = light.skin.max() > 0 ? light.skin + part * (lit.skin - light.skin) : lit.skin }
        next.light.falloff += part * ((lit.fromLeft == next.mirrored ? lit.falloff : 0) - light.falloff)
        next.light.fromLeft = next.mirrored
        // a mask that is on stays on a little past the limit, so it does not blink there
        next.isWorn = abs(next.points.yaw ?? 0) <= Mask.widestYaw + (isWorn ? 5 : 0)
        return next
    }
}

/// Follows faces from one video frame to the next, so the masks neither tremble nor blink.
struct Follower {
    /// People further back come first, so nearer masks cover them.
    var wearers: [Wearer] = []

    /// Takes the faces found in a new frame.
    mutating func see(_ faces: [(points: FacePoints, light: Light)]) {
        var before = wearers
        var now: [Wearer] = []
        for face in faces {
            func far(_ i: Int) -> Double { hypot(before[i].points.nose.x - face.points.nose.x, before[i].points.nose.y - face.points.nose.y) }
            if let near = before.indices.min(by: { far($0) < far($1) }), far(near) < 0.6 * face.points.size {
                now.append(before.remove(at: near).moved(to: face.points, face.light))
            } else {
                now.append(Wearer(face.points, face.light))
            }
        }
        // a face missed for a moment keeps its mask, so one bad frame does not make it blink
        for var lost in before where lost.missed < 3 {
            lost.missed += 1
            now.append(lost)
        }
        wearers = now.sorted { $0.points.size < $1.points.size }
    }
}

extension FacePoints {
    /// Part of the way (0 to 1) from here to another reading of the same face.
    func moved(_ part: Double, towards to: FacePoints) -> FacePoints {
        func mix(_ a: CGPoint, _ b: CGPoint) -> CGPoint { CGPoint(x: a.x + part * (b.x - a.x), y: a.y + part * (b.y - a.y)) }
        func mix(_ a: Double?, _ b: Double?) -> Double? { a.flatMap { a in b.map { a + part * ($0 - a) } } ?? b }
        return FacePoints(leftEye: mix(leftEye, to.leftEye), rightEye: mix(rightEye, to.rightEye), nose: mix(nose, to.nose),
                          mouth: mix(mouth, to.mouth), chin: mix(chin, to.chin), yaw: mix(yaw, to.yaw), pitch: mix(pitch, to.pitch))
    }
}
