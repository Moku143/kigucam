import XCTest
@testable import KiguCam

final class HairTests: XCTestCase {
    private let (width, height) = (96, 128)
    private let green: [UInt8] = [150, 190, 140], skin: [UInt8] = [230, 200, 180], black: [UInt8] = [35, 35, 40], blue: [UInt8] = [60, 110, 190]
    private let face = FacePoints(leftEye: CGPoint(x: 42, y: 44), rightEye: CGPoint(x: 54, y: 44), nose: CGPoint(x: 48, y: 52),
                                  mouth: CGPoint(x: 48, y: 58), chin: CGPoint(x: 48, y: 65))
    private func moved(_ face: FacePoints, by dx: Double) -> FacePoints {
        func m(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x + dx, y: p.y) }
        return FacePoints(leftEye: m(face.leftEye), rightEye: m(face.rightEye), nose: m(face.nose), mouth: m(face.mouth), chin: m(face.chin))
    }

    /// A head with black hair round it and two strands hanging down to row 85, over a shirt.
    /// The model is sure of the hair down to row `sure`, half believes in it down to row `half`, and has all but lost the rest.
    /// With `dx`, everybody stands that many cells further to the right.
    private func scene(shirt: [UInt8], from top: Int = 92, sure: Int = 72, half: Int = 82, shirtChance: UInt8 = 0, dx: Int = 0) -> (rgba: [UInt8], chance: [UInt8], isHair: [Bool]) {
        var rgba = [UInt8](), chance = [UInt8](), isHair = [Bool]()
        for y in 0..<height {
            for column in 0..<width {
                let x = column - dx
                func inside(_ cx: Double, _ cy: Double, _ rx: Double, _ ry: Double) -> Bool { pow((Double(x) - cx) / rx, 2) + pow((Double(y) - cy) / ry, 2) < 1 }
                let isFace = inside(48, 48, 13, 17), isNeck = (43...53).contains(x) && (62..<top).contains(y)
                let hair = !isFace && !isNeck && (inside(48, 44, 20, 24) || ((28...38).contains(x) || (58...68).contains(x)) && (44...85).contains(y))
                rgba += (hair ? black : isFace || isNeck ? skin : y >= top ? shirt : green) + [255]
                chance.append(hair ? (y < sure ? 230 : y < half ? 60 : 5) : y >= top ? shirtChance : 0)
                isHair.append(hair)
            }
        }
        return (rgba, chance, isHair)
    }

    private func colour(_ patch: HairPatch, _ x: Int, _ y: Int) -> [Int] { (0..<3).map { Int(patch.paint[(y * width + x) * 4 + $0]) } }
    private func gap(_ a: [Int], _ b: [UInt8]) -> Int { zip(a, b).map { abs($0 - Int($1)) }.max()! }

    func testLongHairIsCoveredToItsEnds() throws {
        let (rgba, chance, isHair) = scene(shirt: blue)
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        XCTAssertEqual(isHair.indices.filter { isHair[$0] && patch.cover[$0] < 255 }.count, 0, "hair left uncovered")
        for (x, y) in [(2, 2), (90, 60), (48, 50), (48, 115), (10, 120)] {              // background, the face, the shirt
            XCTAssertEqual(patch.cover[y * width + x], 0, "\(x), \(y)")
        }
        XCTAssertLessThan(gap(colour(patch, 33, 60), green), 30)                         // the soft guess for a strand beside the neck: background
        XCTAssertLessThan(gap(colour(patch, 48, 22), green), 30)                         // and for the top of the head
    }

    /// A black shirt right under black hair. Where the model is sure there is no hair, nothing is taken; where it is
    /// not, a strip of the shirt goes along, but no more than a strip.
    func testClothesOfTheHairsColourAreNotTakenAlong() throws {
        let (rgba, sure, _) = scene(shirt: black, from: 86, sure: 75, half: 86)
        let exact = try XCTUnwrap(HairPatch(rgba: rgba, chance: sure, width: width, height: height, faces: [face]))
        for (x, y) in [(33, 92), (48, 110), (10, 120)] { XCTAssertEqual(exact.cover[y * width + x], 0, "\(x), \(y)") }

        let unsure = scene(shirt: black, from: 86, sure: 75, half: 86, shirtChance: 6).chance
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: unsure, width: width, height: height, faces: [face]))
        XCTAssertEqual(patch.cover[88 * width + 33], 255)
        for (x, y) in [(33, 100), (48, 110), (10, 120), (86, 100)] { XCTAssertEqual(patch.cover[y * width + x], 0, "\(x), \(y)") }
    }

    func testThePaintIsWhatLiesBesideTheHairMirrored() throws {
        let (rgba, chance, _) = scene(shirt: blue)
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        func source(_ x: Int, _ y: Int) -> [UInt8] {
            let from = x + Int(patch.shift[y * width + x].rounded())
            return Array(rgba[(y * width + from) * 4..<(y * width + from) * 4 + 3])
        }
        // the strand left of the neck takes background from its left, the right one from its right, never the neck between them
        for y in [56, 66, 76] {
            for x in 28...38 {
                XCTAssertLessThan(patch.shift[y * width + x], 0, "\(x), \(y)")
                XCTAssertEqual(source(x, y), green, "\(x), \(y)")
                XCTAssertGreaterThan(patch.shift[y * width + 96 - x], 0, "\(96 - x), \(y)")
                XCTAssertEqual(source(96 - x, y), green, "\(96 - x), \(y)")
            }
            XCTAssertEqual(patch.sharp[y * width + 33], 255)
        }
        // mirrored at the edge: the deeper in the hair, the further out it reaches
        XCTAssertLessThan(patch.shift[66 * width + 36], patch.shift[66 * width + 30])
        // and nothing moves where nothing is painted
        for (x, y) in [(2, 2), (90, 60), (48, 50), (48, 115)] {
            XCTAssertEqual(patch.shift[y * width + x], 0)
            XCTAssertEqual(patch.sharp[y * width + x], 255)
        }
    }

    func testVideoKeepsCoveringForAMomentWhatItCoveredBefore() throws {
        // a frame ago the head was 30 cells further to the left
        let earlier = scene(shirt: blue, dx: -30)
        let before = try XCTUnwrap(HairPatch(rgba: earlier.rgba, chance: earlier.chance, width: width, height: height, faces: [moved(face, by: -30)]))
        XCTAssertEqual(before.cover[40 * width + 4], 255)
        let (rgba, chance, isHair) = scene(shirt: blue)
        var patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face], before: before))
        XCTAssertEqual(patch.cover[40 * width + 4], 223)                                 // where its hair was: still covered, fading
        XCTAssertEqual(isHair.indices.filter { isHair[$0] && patch.cover[$0] < 255 }.count, 0, "hair left uncovered")
        for _ in 0..<8 { patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face], before: patch)) }
        XCTAssertEqual(patch.cover[40 * width + 4], 0)                                   // and gone a few frames later
    }

    func testNoHairNoPatch() {
        let (rgba, _, _) = scene(shirt: blue)
        XCTAssertNil(HairPatch(rgba: rgba, chance: [UInt8](repeating: 0, count: width * height), width: width, height: height, faces: [face]))
        XCTAssertNil(HairPatch(rgba: rgba, chance: scene(shirt: blue).chance, width: width, height: height, faces: []))
    }
}
