import XCTest
@testable import KiguCam

final class FollowTests: XCTestCase {
    private func face(_ x: Double, _ y: Double, size s: Double = 100, yaw: Double? = 0) -> FacePoints {
        FacePoints(leftEye: CGPoint(x: x - 0.27 * s, y: y - s), rightEye: CGPoint(x: x + 0.27 * s, y: y - s), nose: CGPoint(x: x, y: y - 0.6 * s),
                   mouth: CGPoint(x: x, y: y - 0.42 * s), chin: CGPoint(x: x, y: y), yaw: yaw, pitch: 0)
    }

    private func follow(_ frames: [[(points: FacePoints, light: Light)]], from start: Follower = Follower()) -> Follower {
        frames.reduce(into: start) { $0.see($1) }
    }

    func testTremblingIsSmoothedAndARealMoveIsFollowed() {
        var follower = follow([[(face(500, 500), Light())]])
        follower.see([(face(501, 500), Light())])                               // 1% of the face: trembling
        XCTAssertEqual(Double(follower.wearers[0].points.chin.x), 500.25, accuracy: 0.01)
        follower.see([(face(545, 520), Light())])                               // half a face width: a move
        XCTAssertEqual(follower.wearers[0].points, face(545, 520))
    }

    func testAFaceMissedForAMomentKeepsItsMask() {
        var follower = follow([[(face(500, 500), Light())]])
        follower.wearers[0].view = 7
        for _ in 0..<3 { follower.see([]) }
        XCTAssertEqual(follower.wearers.map(\.view), [7])
        follower.see([(face(503, 500), Light())])                               // back again: still the same wearer
        XCTAssertEqual(follower.wearers.map(\.view), [7])
        for _ in 0..<4 { follower.see([]) }
        XCTAssertTrue(follower.wearers.isEmpty)
    }

    func testEveryFaceKeepsItsOwnMaskAndTheNearestIsDrawnLast() {
        var follower = follow([[(face(300, 400, size: 80), Light()), (face(900, 500, size: 160), Light())]])
        XCTAssertEqual(follower.wearers.map(\.points.size), [80, 160])
        follower.wearers[0].view = 3
        follower.wearers[1].view = 9
        follower.see([(face(905, 500, size: 160), Light()), (face(302, 400, size: 80), Light())])      // found in the other order
        XCTAssertEqual(follower.wearers.map(\.view), [3, 9])
        follower.see([(face(905, 500, size: 160), Light()), (face(302, 400, size: 200), Light())])     // the far one came close
        XCTAssertEqual(follower.wearers.map(\.view), [9, 3])
    }

    func testAHeadTurnedTooFarWearsNoMask() {
        XCTAssertTrue(Wearer(face(0, 0, yaw: -45), Light()).isWorn)
        XCTAssertFalse(Wearer(face(0, 0, yaw: 46), Light()).isWorn)
        XCTAssertTrue(Wearer(face(0, 0, yaw: nil), Light()).isWorn)

        func turned(to yaw: Double, from follower: Follower) -> Follower {
            follow(Array(repeating: [(face(500, 500, yaw: yaw), Light())], count: 40), from: follower)
        }
        var follower = turned(to: 44, from: Follower())
        XCTAssertTrue(follower.wearers[0].isWorn)
        follower = turned(to: -48, from: follower)                              // a little past the limit: stays on, so it does not blink
        XCTAssertTrue(follower.wearers[0].isWorn)
        follower = turned(to: -53, from: follower)
        XCTAssertFalse(follower.wearers[0].isWorn)
        follower = turned(to: -47, from: follower)                              // and comes back on only inside the limit
        XCTAssertFalse(follower.wearers[0].isWorn)
        follower = turned(to: -43, from: follower)
        XCTAssertTrue(follower.wearers[0].isWorn)
    }

    func testOnlyClearSideLightTurnsTheMaskAround() {
        func lit(fromLeft: Bool, _ falloff: Double) -> [(points: FacePoints, light: Light)] {
            [(face(500, 500), Light(exposure: 0.8, fromLeft: fromLeft, falloff: falloff))]
        }
        var follower = follow([lit(fromLeft: true, 0.3)])
        XCTAssertTrue(follower.wearers[0].mirrored)
        follower = follow(Array(repeating: lit(fromLeft: false, 0.05), count: 40), from: follower)     // faint light from the other side
        XCTAssertTrue(follower.wearers[0].mirrored)
        XCTAssertEqual(follower.wearers[0].light.falloff, 0, accuracy: 0.01)                           // and no shading on the wrong side
        follower.see(lit(fromLeft: false, 0.3))
        XCTAssertFalse(follower.wearers[0].mirrored)
        XCTAssertFalse(Wearer(face(0, 0), Light(fromLeft: true)).mirrored)                             // even light: as drawn

        // brightness follows gently
        follower = follow([lit(fromLeft: false, 0)])
        follower.see([(face(500, 500), Light(exposure: 0.4))])
        XCTAssertEqual(follower.wearers[0].light.exposure, 0.74, accuracy: 1e-9)
    }
}
