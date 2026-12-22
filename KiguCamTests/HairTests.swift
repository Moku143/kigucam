import XCTest
@testable import KiguCam

final class HairTests: XCTestCase {
    private let (width, height) = (96, 128)
    private let green: [UInt8] = [150, 190, 140], skin: [UInt8] = [230, 200, 180], black: [UInt8] = [35, 35, 40], blue: [UInt8] = [60, 110, 190]
    private let face = FacePoints(leftEye: CGPoint(x: 42, y: 44), rightEye: CGPoint(x: 54, y: 44), nose: CGPoint(x: 48, y: 52),
                                  mouth: CGPoint(x: 48, y: 58), chin: CGPoint(x: 48, y: 65))

    /// A head with black hair round it and two strands hanging down to row 85, over a shirt.
    /// The model is sure of the hair down to row `sure`, half believes in it down to row `half`, and has all but lost the rest.
    private func scene(shirt: [UInt8], from top: Int = 92, sure: Int = 72, half: Int = 82, shirtChance: UInt8 = 0) -> (rgba: [UInt8], chance: [UInt8], isHair: [Bool]) {
        var rgba = [UInt8](), chance = [UInt8](), isHair = [Bool]()
        for y in 0..<height {
            for x in 0..<width {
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

    func testLongHairIsCoveredToItsEndsAndPaintedWithWhatIsBesideIt() throws {
        let (rgba, chance, isHair) = scene(shirt: blue)
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        XCTAssertEqual(isHair.indices.filter { isHair[$0] && patch.cover[$0] < 255 }.count, 0, "hair left uncovered")
        for (x, y) in [(2, 2), (90, 60), (48, 50), (48, 115), (10, 120)] {              // background, the face, the shirt
            XCTAssertEqual(patch.cover[y * width + x], 0, "\(x), \(y)")
        }
        XCTAssertLessThan(gap(colour(patch, 33, 60), green), 30)                         // a strand beside the neck: background behind it
        XCTAssertLessThan(gap(colour(patch, 63, 84), green), 30)                         // an end the model had lost
        XCTAssertLessThan(gap(colour(patch, 48, 22), green), 30)                         // the top of the head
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

    func testVideoKeepsCoveringForAMomentWhatItCoveredBefore() throws {
        let (rgba, chance, isHair) = scene(shirt: blue)
        var before = [UInt8](repeating: 0, count: width * height)
        for y in 100..<110 { for x in 5..<15 { before[y * width + x] = 255 } }           // on the shirt, away from the hair
        var patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face], before: before))
        XCTAssertEqual(patch.cover[105 * width + 10], 159)
        XCTAssertEqual(isHair.indices.filter { isHair[$0] && patch.cover[$0] < 255 }.count, 0, "hair left uncovered")
        XCTAssertLessThan(gap(colour(patch, 10, 105), blue), 30)                         // painted with what is around it there
        for _ in 0..<8 { patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face], before: patch.cover)) }
        XCTAssertEqual(patch.cover[105 * width + 10], 0)                                 // and gone a few frames later
    }

    func testNoHairNoPatch() {
        let (rgba, _, _) = scene(shirt: blue)
        XCTAssertNil(HairPatch(rgba: rgba, chance: [UInt8](repeating: 0, count: width * height), width: width, height: height, faces: [face]))
        XCTAssertNil(HairPatch(rgba: rgba, chance: scene(shirt: blue).chance, width: width, height: height, faces: []))
    }
}
