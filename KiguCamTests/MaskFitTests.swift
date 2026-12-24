import XCTest
@testable import KiguCam

final class MaskFitTests: XCTestCase {
    /// The wearer's face points in cm, as Tools/maskmaker/geometry.py places them (y up, z towards the camera).
    private let face3D: [(Double, Double, Double)] = [(-3.17, 2.6, 5.2), (3.17, 2.6, 5.2), (0, -2.12, 7.61), (0, -4.38, 6.65), (0, -9.43, 5.81)]

    private func project(yaw: Double, pitch: Double, scale s: Double, center: CGPoint) -> [CGPoint] {
        let (a, b) = (yaw * .pi / 180, pitch * .pi / 180)
        return face3D.map { x, y, z in
            let (y1, z1) = (y * cos(b) - z * sin(b), y * sin(b) + z * cos(b))
            return CGPoint(x: Double(center.x) + s * (x * cos(a) + z1 * sin(a)), y: Double(center.y) - s * y1)
        }
    }

    private lazy var mask = Mask(id: "t", name: "t", color: "#FFFFFF", order: 0, views: [-60, -44, -30, -18, -8, 0, 8, 18, 30, 44, 60].flatMap { yaw in
        [-24, -11, 0, 11, 24].map { pitch in
            Mask.View(file: "", yaw: yaw, pitch: pitch, size: [1500, 1400],
                      points: project(yaw: yaw, pitch: pitch, scale: 38, center: CGPoint(x: 740, y: 700)).map { [Double($0.x), Double($0.y)] })
        }
    })

    private func face(yaw: Double, pitch: Double, roll: Double, scale: Double, known: Bool = true, noise: Double = 0, seed: UInt64 = 1) -> FacePoints {
        var rng = SplitMix(state: seed)
        let r = roll * .pi / 180
        let p = project(yaw: yaw, pitch: pitch, scale: scale, center: .zero).map { q -> CGPoint in
            let (x, y) = (Double(q.x) + Double.random(in: -noise...noise, using: &rng), Double(q.y) + Double.random(in: -noise...noise, using: &rng))
            return CGPoint(x: x * cos(r) - y * sin(r) + 1500, y: x * sin(r) + y * cos(r) + 1900)
        }
        return FacePoints(leftEye: p[0], rightEye: p[1], nose: p[2], mouth: p[3], chin: p[4], yaw: known ? abs(yaw) : nil, pitch: known ? abs(pitch) : nil)
    }

    func testPicksTheMatchingAngleSizeAndTilt() throws {
        for mirrored in [false, true] {
            for (i, view) in mask.views.enumerated() {
                let f = face(yaw: mirrored ? -view.yaw : view.yaw, pitch: view.pitch, roll: 17, scale: 95)
                let p = try XCTUnwrap(mask.place(on: f, mirrored: mirrored))
                XCTAssertEqual(p.view, i, "yaw \(view.yaw) pitch \(view.pitch) mirrored \(mirrored)")
                XCTAssertEqual(p.scale, 95.0 / 38, accuracy: 0.001)
                XCTAssertEqual(mirrored, p.a * p.d - p.b * p.c < 0)
            }
        }
    }

    func testMapsTheWearersPointsOntoTheFace() throws {
        let f = face(yaw: 12, pitch: -5, roll: -25, scale: 60)
        for mirrored in [false, true] {
            let p = try XCTUnwrap(mask.place(on: f, mirrored: mirrored))
            var q = mask.views[p.view].points.map { p.apply(CGPoint(x: $0[0], y: $0[1])) }
            if mirrored { q.swapAt(0, 1) }
            for (a, b) in zip(q, f.all) { XCTAssertLessThan(hypot(a.x - b.x, a.y - b.y), f.size * 0.05) }
        }
    }

    /// Landmarks on real faces wobble and people's proportions differ: the angle may be off by a step, not by a lot.
    func testStaysCloseWhenThePointsAreNoisy() throws {
        var worst = 0.0
        for seed in 1...200 {
            let yaw = Double(seed % 91) - 45, pitch = Double(seed % 41) - 20
            let f = face(yaw: yaw, pitch: pitch, roll: Double(seed % 60) - 30, scale: 80, noise: 80 * 0.25, seed: UInt64(seed))
            let v = mask.views[try XCTUnwrap(mask.place(on: f, mirrored: false)).view]
            worst = max(worst, abs(v.yaw - yaw))
            XCTAssertLessThan(abs(v.pitch - pitch), 26)
        }
        XCTAssertLessThan(worst, 20)
    }

    /// A smaller size takes off the width and half as much off the height, and the chin stays where it is.
    func testASmallerMaskStaysOnTheChin() throws {
        let f = face(yaw: 18, pitch: 0, roll: 20, scale: 70)
        for mirrored in [false, true] {
            let full = try XCTUnwrap(mask.place(on: f, mirrored: mirrored))
            let small = try XCTUnwrap(mask.place(on: f, mirrored: mirrored, size: 0.6))
            XCTAssertEqual(small.view, full.view)
            let p = mask.views[full.view].points.map { CGPoint(x: $0[0], y: $0[1]) }
            func between(_ a: CGPoint, _ b: CGPoint) -> Double { hypot(a.x - b.x, a.y - b.y) }
            XCTAssertEqual(between(small.apply(p[4]), full.apply(p[4])), 0, accuracy: 1e-6)
            XCTAssertEqual(between(small.apply(p[0]), small.apply(p[1])), 0.6 * between(full.apply(p[0]), full.apply(p[1])), accuracy: 1e-6)
            let above = CGPoint(x: p[4].x, y: p[4].y - 500)                    // straight up from the chin in the picture
            XCTAssertEqual(between(small.apply(above), small.apply(p[4])), 0.8 * between(full.apply(above), full.apply(p[4])), accuracy: 1e-6)
            XCTAssertEqual(small.scale, 0.6 * full.scale, accuracy: 1e-9)
        }
    }

    /// In video the angle that is on stays on near the border between two angles, and gives way once the head has clearly turned.
    func testVideoKeepsTheAngleUntilTheHeadHasClearlyTurned() throws {
        func view(yaw: Double, keeping: Int?) throws -> Double {
            mask.views[try XCTUnwrap(mask.place(on: face(yaw: yaw, pitch: 0, roll: 0, scale: 80), mirrored: false, keeping: keeping)).view].yaw
        }
        let was18 = try XCTUnwrap(mask.views.firstIndex { $0.yaw == 18 && $0.pitch == 0 })
        XCTAssertEqual(try view(yaw: 25, keeping: nil), 30)
        XCTAssertEqual(try view(yaw: 25, keeping: was18), 18)
        XCTAssertEqual(try view(yaw: 29, keeping: was18), 30)
    }

    func testCoreImageMoveIsTheSameMove() throws {
        let p = try XCTUnwrap(mask.place(on: face(yaw: -20, pitch: 8, roll: 12, scale: 70), mirrored: true))
        let m = p.yUp(pictureHeight: 1400, photoHeight: 4032)
        let q = p.apply(CGPoint(x: 210, y: 350))
        let (x, y) = (210.0, 1400.0 - 350.0)
        XCTAssertEqual(m[0] * x + m[2] * y + m[4], Double(q.x), accuracy: 1e-6)
        XCTAssertEqual(m[1] * x + m[3] * y + m[5], 4032 - Double(q.y), accuracy: 1e-6)
    }

    /// A mask names the colour of its skin; the wearer's own neck is shown in it. In linear light: white is 1, and
    /// sRGB's middle grey (188) is a half.
    func testAMaskNamesItsSkin() {
        var named = mask
        XCTAssertNil(named.tone)
        named.skin = "#FFBC00"
        let tone = named.tone ?? SIMD3(repeating: -1)
        XCTAssertEqual(tone.x, 1, accuracy: 1e-9)
        XCTAssertEqual(tone.y, 0.5, accuracy: 0.01)
        XCTAssertEqual(tone.z, 0, accuracy: 1e-9)
        for bad in ["FFBC00", "#FFBC0", "#GGBC00", ""] {
            named.skin = bad
            XCTAssertNil(named.tone, bad)
        }
    }

    func testLight() {
        let f = FacePoints(leftEye: CGPoint(x: 40, y: 40), rightEye: CGPoint(x: 60, y: 40), nose: CGPoint(x: 50, y: 50), mouth: CGPoint(x: 50, y: 60), chin: CGPoint(x: 50, y: 75))
        func photo(_ left: [UInt8], _ right: [UInt8], _ rest: [UInt8]) -> [UInt8] {
            (0..<100 * 100).flatMap { i -> [UInt8] in
                let (x, y) = (i % 100, i / 100)
                return (30..<70).contains(x) && (30..<75).contains(y) ? (x < 50 ? left : right) : rest
            }
        }
        let day = Light.measure(rgba: photo([224, 172, 140, 255], [224, 172, 140, 255], [130, 130, 130, 255]), width: 100, height: 100, face: f)
        XCTAssertEqual(day.exposure, 1, accuracy: 0.1); XCTAssertEqual(day.blue, 1, accuracy: 0.06); XCTAssertEqual(day.falloff, 0)
        // dark skin in the same light: the mask stays bright
        let dark = Light.measure(rgba: photo([92, 56, 41, 255], [92, 56, 41, 255], [130, 130, 130, 255]), width: 100, height: 100, face: f)
        XCTAssertEqual(dark.exposure, day.exposure, accuracy: 0.1); XCTAssertEqual(dark.blue, 1, accuracy: 0.08)
        // lit from the left by a warm lamp at night
        let lamp = Light.measure(rgba: photo([200, 120, 60, 255], [60, 34, 16, 255], [14, 10, 8, 255]), width: 100, height: 100, face: f)
        XCTAssertTrue(lamp.fromLeft); XCTAssertGreaterThan(lamp.falloff, 0.3); XCTAssertLessThan(lamp.exposure, 0.75); XCTAssertLessThan(lamp.blue, 0.9); XCTAssertGreaterThan(lamp.red, 1.05)
    }
}

private struct SplitMix: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}
