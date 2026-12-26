import XCTest
@testable import KiguCam

final class HairTests: XCTestCase {
    private let (width, height) = (96, 128)
    private let green: [UInt8] = [150, 190, 140], lighter: [UInt8] = [160, 200, 150], pale: [UInt8] = [205, 215, 190], skin: [UInt8] = [230, 200, 180], black: [UInt8] = [35, 35, 40], blue: [UInt8] = [60, 110, 190]
    private let face = FacePoints(leftEye: CGPoint(x: 42, y: 44), rightEye: CGPoint(x: 54, y: 44), nose: CGPoint(x: 48, y: 52),
                                  mouth: CGPoint(x: 48, y: 58), chin: CGPoint(x: 48, y: 65))
    private func moved(_ face: FacePoints, by dx: Double) -> FacePoints {
        func m(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x + dx, y: p.y) }
        return FacePoints(leftEye: m(face.leftEye), rightEye: m(face.rightEye), nose: m(face.nose), mouth: m(face.mouth), chin: m(face.chin))
    }

    /// A head with black hair round it and two strands hanging down to row 85, over a shirt.
    /// The model is sure of the hair down to row `sure`, half believes in it down to row `half`, and has all but lost the rest
    /// (as it comes, it is sure of all of it).
    /// With `dx`, everybody stands that many cells further to the right. `striped`: a wall with a stripe every 6 rows.
    private func scene(shirt: [UInt8], from top: Int = 92, sure: Int = 86, half: Int = 86, shirtChance: UInt8 = 0, dx: Int = 0, strands: Bool = true, striped: Bool = false) -> (rgba: [UInt8], chance: [UInt8], isHair: [Bool]) {
        var rgba = [UInt8](), chance = [UInt8](), isHair = [Bool]()
        for y in 0..<height {
            for column in 0..<width {
                let x = column - dx
                func inside(_ cx: Double, _ cy: Double, _ rx: Double, _ ry: Double) -> Bool { pow((Double(x) - cx) / rx, 2) + pow((Double(y) - cy) / ry, 2) < 1 }
                let isFace = inside(48, 48, 13, 17), isNeck = (40...56).contains(x) && (62..<top).contains(y)
                let hair = !isFace && !isNeck && (inside(48, 44, 20, 24) || strands && ((28...38).contains(x) || (58...68).contains(x)) && (44...85).contains(y))
                rgba += (hair ? black : isFace || isNeck ? skin : y >= top ? shirt : wall(y, striped)) + [255]
                chance.append(hair ? (y < sure ? 230 : y < half ? 60 : 5) : y >= top ? shirtChance : 0)
                isHair.append(hair)
            }
        }
        return (rgba, chance, isHair)
    }

    private func wall(_ y: Int, _ striped: Bool) -> [UInt8] { striped && y % 12 < 6 ? pale : green }
    /// The colour of the place a cell takes its picture from.
    private func source(_ patch: HairPatch, _ rgba: [UInt8], _ x: Int, _ y: Int) -> [UInt8] {
        let from = (y + Int(patch.shift[y * width + x].y)) * width + x + Int(patch.shift[y * width + x].x)
        return Array(rgba[from * 4..<from * 4 + 3])
    }

    func testTheWholeHeadIsCoveredAndLongHairToItsEnds() throws {
        let (rgba, chance, isHair) = scene(shirt: blue)
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        XCTAssertEqual(isHair.indices.filter { isHair[$0] && patch.cover[$0] < 255 }.count, 0, "hair left uncovered")
        for (x, y) in [(48, 40), (40, 44), (56, 50), (48, 33)] { XCTAssertEqual(patch.cover[y * width + x], 255, "the face at \(x), \(y)") }
        // background, the chin and the neck (the mask stands on them), the shirt
        for (x, y) in [(2, 2), (90, 60), (48, 62), (48, 75), (48, 115), (10, 120)] { XCTAssertEqual(patch.cover[y * width + x], 0, "\(x), \(y)") }
        XCTAssertEqual(source(patch, rgba, 33, 60), green)                               // a strand beside the neck shows background
        XCTAssertEqual(source(patch, rgba, 48, 22), green)                               // and so does the top of the head
        XCTAssertEqual(patch.anchor, SIMD2(48, 44))
    }

    /// Only hair goes, never what is behind or beside it. What the model itself calls hair is hair. Strand ends it
    /// only half believes in stay where they are: half a belief is a shadow or a dark coat as often as it is hair.
    func testHalfBelievedHairIsLeftAlone() throws {
        let (rgba, chance, _) = scene(shirt: blue, sure: 72, half: 82)
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        for y in [60, 70] { XCTAssertEqual(patch.cover[y * width + 33], 255, "row \(y)") }
        for y in [78, 84] { XCTAssertEqual(patch.cover[y * width + 33], 0, "row \(y)") }
        for (x, y) in [(2, 2), (90, 60), (48, 75), (10, 120)] { XCTAssertEqual(patch.cover[y * width + x], 0, "\(x), \(y)") }
    }

    /// A black shirt right under black hair stays, whether the model is sure there is no hair on it or half believes
    /// there is: having the hair's colour makes nothing hair.
    func testClothesOfTheHairsColourAreNotTakenAlong() throws {
        for shirtChance: UInt8 in [0, 60] {
            let (rgba, chance, _) = scene(shirt: black, from: 86, shirtChance: shirtChance)
            let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
            XCTAssertEqual(patch.cover[84 * width + 33], 255)                            // the strand itself
            for (x, y) in [(33, 92), (48, 110), (10, 120), (86, 100)] { XCTAssertEqual(patch.cover[y * width + x], 0, "\(x), \(y), shirt believed \(shirtChance)") }
        }
    }

    /// The throat is left as it is whatever the model makes of it, and half a belief is not enough anywhere:
    /// a dark collar round the neck and a dark coat on a hanger behind the head both stay.
    func testTheThroatAndACoatBesideTheHeadAreLeftAlone() throws {
        var (rgba, chance, _) = scene(shirt: blue)
        func paint(_ xs: ClosedRange<Int>, _ ys: Range<Int>, believed: UInt8) {
            for y in ys {
                for x in xs {
                    let i = y * width + x
                    rgba.replaceSubrange(i * 4..<i * 4 + 3, with: black)
                    chance[i] = believed
                }
            }
        }
        paint(40...56, 70..<76, believed: 90)                       // a black collar across the neck
        paint(69...95, 30..<70, believed: 60)                       // a black coat right beside the hair
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        for (x, y) in [(48, 72), (43, 71), (53, 74), (48, 66), (48, 80)] { XCTAssertEqual(patch.cover[y * width + x], 0, "the throat at \(x), \(y)") }
        for x in [40, 56] { XCTAssertLessThan(patch.cover[72 * width + x], 128, "the edge of the throat at \(x)") }      // only the soft edge of the strand beside it
        for (x, y) in [(80, 40), (90, 60), (76, 50)] { XCTAssertEqual(patch.cover[y * width + x], 0, "the coat at \(x), \(y)") }
        XCTAssertEqual(patch.cover[50 * width + 63], 255)           // the strand beside it goes as before
    }

    /// Hair and a head are part of somebody. With the outline of the person at hand, nothing outside it is painted
    /// out: not even a dark coat on a hanger that the hair model is sure is hair.
    func testNothingOutsideThePersonIsPaintedOut() throws {
        var (rgba, chance, isHair) = scene(shirt: blue)
        for y in 30..<70 {
            for x in 69...95 {
                rgba.replaceSubrange((y * width + x) * 4..<(y * width + x) * 4 + 3, with: black)
                chance[y * width + x] = 230
            }
        }
        // the person: the head with its hair, the neck and the shirt
        let person: [UInt8] = (0..<width * height).map { i in
            let (x, y) = (Double(i % width), Double(i / width))
            let isFace = pow((x - 48) / 13, 2) + pow((y - 48) / 17, 2) < 1, isBody = (40...56).contains(x) && y >= 62 || y >= 92
            return isHair[i] || isFace || isBody ? 255 : 0
        }
        let alone = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        XCTAssertEqual(alone.cover[50 * width + 85], 255)                                // the hair model alone takes the coat along
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, person: person, width: width, height: height, faces: [face]))
        for (x, y) in [(85, 50), (76, 40), (90, 65)] { XCTAssertEqual(patch.cover[y * width + x], 0, "the coat at \(x), \(y)") }
        XCTAssertEqual(isHair.indices.filter { isHair[$0] && patch.cover[$0] < 255 }.count, 0, "hair left uncovered")
        for (x, y) in [(48, 40), (40, 44), (48, 33)] { XCTAssertEqual(patch.cover[y * width + x], 255, "the face at \(x), \(y)") }
        // an outline that has missed this face is no outline
        let missed = [UInt8](repeating: 0, count: width * height)
        XCTAssertEqual(try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, person: missed, width: width, height: height, faces: [face])).cover, alone.cover)
    }

    /// Clothes are never painted out. A black collar that comes up to the chin beside the throat, which the hair
    /// model is sure is hair, stays where the people model calls it clothes; the hair above it still goes, also where
    /// the people model takes the crown for something worn.
    func testClothesAreNeverPaintedOut() throws {
        var (rgba, chance, isHair) = scene(shirt: blue)
        var clothes = [UInt8](repeating: 0, count: width * height)
        for y in 60..<92 {
            for x in Array(20..<40) + Array(57..<77) where !isHair[y * width + x] || y >= 66 {
                rgba.replaceSubrange((y * width + x) * 4..<(y * width + x) * 4 + 3, with: black)
                chance[y * width + x] = 230
                clothes[y * width + x] = 255
            }
        }
        for y in 20..<30 { for x in 30..<66 { clothes[y * width + x] = 255 } }            // the crown, taken for a hat
        let alone = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        XCTAssertEqual(alone.cover[80 * width + 24], 255)                                // the hair model alone takes the collar for hair
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, clothes: clothes, width: width, height: height, faces: [face]))
        for (x, y) in [(24, 80), (72, 70), (22, 88), (74, 90)] { XCTAssertEqual(patch.cover[y * width + x], 0, "the collar at \(x), \(y)") }
        for (x, y) in [(48, 24), (33, 50), (63, 50)] { XCTAssertEqual(patch.cover[y * width + x], 255, "the hair at \(x), \(y)") }
    }

    /// Where the people model only leans to clothes while the hair model says hair, the cell goes with what it looks
    /// like. The outer layer of long black hair, taken for a hood: it has the hair's colour, and goes. A collar in the
    /// shirt's blue, taken for hair: it has the shirt's colour, and stays.
    func testLeaningToClothesIsSettledByTheLook() throws {
        var (rgba, chance, isHair) = scene(shirt: blue)
        var clothes = [UInt8](repeating: 0, count: width * height)
        for i in 0..<width * height where i / width >= 92 { clothes[i] = 255 }             // the shirt: sure, and no hair on it
        for y in 48..<86 { for x in Array(28..<32) + Array(64..<69) where isHair[y * width + x] { clothes[y * width + x] = 180 } }
        for y in 78..<92 {
            for x in 18..<28 {
                rgba.replaceSubrange((y * width + x) * 4..<(y * width + x) * 4 + 3, with: blue)
                chance[y * width + x] = 230
                clothes[y * width + x] = 180
            }
        }
        let alone = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        XCTAssertEqual(alone.cover[84 * width + 22], 255)                                // the hair model alone takes the collar for hair
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, clothes: clothes, width: width, height: height, faces: [face]))
        XCTAssertEqual(isHair.indices.filter { isHair[$0] && patch.cover[$0] < 255 }.count, 0, "hair left uncovered")
        for (x, y) in [(22, 84), (20, 88), (24, 80)] { XCTAssertEqual(patch.cover[y * width + x], 0, "the collar at \(x), \(y)") }
    }

    /// Hair that the people model is sure is a hood goes all the same, whichever model is the surer, where nothing that
    /// is worn has anything like its colour. A collar of the hair's colour stays, as long as the hair model leaves some
    /// of it alone: then that colour is one the clothes have.
    func testACollarOfTheHairsColourStays() throws {
        var (rgba, chance, isHair) = scene(shirt: blue)
        var clothes = [UInt8](repeating: 0, count: width * height)
        for i in 0..<width * height where i / width >= 92 { clothes[i] = 255 }             // the shirt
        for y in 48..<86 { for x in Array(28..<32) + Array(64..<69) where isHair[y * width + x] { clothes[y * width + x] = x < 48 ? 225 : 255 } }   // less sure than the hair model on one side, surer on the other
        let hood = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, clothes: clothes, width: width, height: height, faces: [face]))
        XCTAssertEqual(isHair.indices.filter { isHair[$0] && hood.cover[$0] < 255 }.count, 0, "hair left uncovered")
        // a black collar beside the neck: the hair model takes the top of it for hair
        for y in 76..<92 {
            for x in 12..<28 {
                rgba.replaceSubrange((y * width + x) * 4..<(y * width + x) * 4 + 3, with: black)
                chance[y * width + x] = y < 82 ? 230 : 0
                clothes[y * width + x] = 225
            }
        }
        let alone = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        XCTAssertEqual(alone.cover[78 * width + 20], 255)                                // the hair model alone takes the collar for hair
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, clothes: clothes, width: width, height: height, faces: [face]))
        for (x, y) in [(20, 78), (14, 80), (24, 77)] { XCTAssertEqual(patch.cover[y * width + x], 0, "the collar at \(x), \(y)") }
    }

    /// What stays of a wearer under a mask is the neck. Where the people model sees bare skin from the mouth down, the
    /// patch says so, for the neck to be shown in the mask's skin: not where the head was painted out, not on clothes,
    /// not far out to the sides, and nowhere when no model told skin from the rest.
    func testTheNeckIsWhereSkinShowsUnderTheChin() throws {
        let (rgba, chance, isHair) = scene(shirt: blue)
        // the people model: the face, the neck (40...56 wide, down to the shirt) and a hand far out to the left are skin
        let skin: [UInt8] = (0..<width * height).map { i in
            let (x, y) = (Double(i % width), Double(i / width))
            let isFace = pow((x - 48) / 13, 2) + pow((y - 48) / 17, 2) < 1 && !isHair[i]
            return isFace || (40...56).contains(x) && (62..<92).contains(y) || (2...8).contains(x) && (70..<80).contains(y) ? 255 : 0
        }
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, skin: skin, width: width, height: height, faces: [face]))
        XCTAssertEqual(patch.neck.count, width * height)
        for (x, y) in [(48, 70), (44, 80), (52, 88)] { XCTAssertEqual(patch.neck[y * width + x], 255, "the neck at \(x), \(y)") }
        for (x, y) in [(48, 40), (48, 30)] { XCTAssertEqual(patch.neck[y * width + x], 0, "painted out at \(x), \(y)") }       // the face, above the mouth
        for (x, y) in [(48, 100), (20, 110), (5, 75), (90, 20)] { XCTAssertEqual(patch.neck[y * width + x], 0, "\(x), \(y)") } // the shirt, the hand, the room
        XCTAssertEqual(try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face])).neck, [])
    }

    /// A neck is not the colour of a cheek: it lies in shadow and has less blush. The patch says how the two differ,
    /// brightness aside, so that what turns the cheeks into the mask's colour does not leave the neck greenish.
    func testTheNecksHueIsMeasuredAgainstTheCheeks() throws {
        let (plain, chance, _) = scene(shirt: blue)
        var rgba = plain
        let skin: [UInt8] = (0..<width * height).map { i in (40...56).contains(i % width) && (62..<92).contains(i / width) ? 255 : 0 }
        let same = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, skin: skin, width: width, height: height, faces: [face])).neckHue
        for got in [same.x, same.y, same.z] { XCTAssertEqual(got, 1, accuracy: 0.001) }   // drawn in the one colour
        // darker and yellower under the chin: as bright as the cheeks, it has more red and far less blue than they
        for y in 66..<92 { for x in 40...56 { rgba.replaceSubrange((y * width + x) * 4..<(y * width + x) * 4 + 3, with: [170, 140, 115]) } }
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, skin: skin, width: width, height: height, faces: [face]))
        for (got, wanted) in zip([patch.neckHue.x, patch.neckHue.y, patch.neckHue.z], [1.094, 0.976, 0.807] as [Float]) { XCTAssertEqual(got, wanted, accuracy: 0.02) }
        XCTAssertEqual(try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face])).neckHue, SIMD3(1, 1, 1))
    }

    /// A head as wide as the ellipse of the scene, less a margin: what a mask of that size hides of the picture.
    private func masked(by rx: Double = 17, _ ry: Double = 21) -> [UInt8] {
        (0..<width * height).map { i in pow((Double(i % width) - 48) / rx, 2) + pow((Double(i / width) - 44) / ry, 2) < 1 ? 255 : 0 }
    }

    func testTheHoleIsFilledWithRealPictureAndNeverWithSkin() throws {
        let (rgba, chance, _) = scene(shirt: blue)
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        // the strands beside the neck, the hair round the head and the face itself: all background, from outside the hole
        for (x, y) in [(33, 56), (33, 66), (33, 76), (63, 56), (63, 66), (63, 76), (48, 22), (30, 40), (66, 40), (48, 40), (40, 46)] {
            let i = y * width + x, from = i + Int(patch.shift[i].y) * width + Int(patch.shift[i].x)
            XCTAssertNotEqual(from, i, "\(x), \(y) is its own place")
            XCTAssertLessThan(patch.cover[from], 128, "\(x), \(y) is filled from inside the hole")
            XCTAssertEqual(source(patch, rgba, x, y), green, "\(x), \(y)")
        }
        // and nothing moves where nothing is painted
        for (x, y) in [(2, 2), (90, 60), (48, 62), (48, 115)] { XCTAssertEqual(patch.shift[y * width + x], .zero) }
        // Whole pieces, each moved as it is: with no mask to hide any of it, one to the left of the head and one to the right.
        let moves = Set(patch.shift.indices.filter { patch.cover[$0] >= 128 }.map { [patch.shift[$0].x, patch.shift[$0].y] })
        XCTAssertEqual(moves.count, 2, "\(moves)")
        XCTAssertEqual(Set(moves.map { $0[1] }), [0])
        XCTAssertEqual(Set(moves.map { $0[0] > 0 }), [false, true])
    }

    /// What a mask hides has only to be real picture. What shows round it is laid out with care: each piece goes no
    /// further than it has to, so it shows what lies right beside it, and takes a margin of what the mask hides along.
    func testOnlyWhatShowsRoundAMaskIsLaidOutInPieces() throws {
        let (rgba, chance, _) = scene(shirt: blue)
        let whole = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        let patch = whole.hiding(masked())
        XCTAssertEqual(try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face], hidden: masked())), patch)
        XCTAssertEqual(patch.cover, whole.cover)
        // the strand to the left of the neck, below the mask: from just beyond it, nearer than when the whole head had to move
        let (strand, before) = (patch.shift[70 * width + 33], whole.shift[70 * width + 33])
        XCTAssertEqual(strand.y, 0)
        XCTAssertLessThan(strand.x, -6)                                                  // beyond its own edge (6 cells away), with something to spare
        XCTAssertGreaterThan(strand.x, before.x + 4, "\(strand.x) against \(before.x)")
        for y in 60..<84 { XCTAssertEqual(patch.shift[y * width + 33], strand, "row \(y)") }       // one piece, one move
        XCTAssertEqual(source(patch, rgba, 33, 70), green)
        // every cell of the hole is real picture from outside it, the hidden ones as well
        for i in 0..<width * height where patch.cover[i] >= 128 {
            let from = i + Int(patch.shift[i].y) * width + Int(patch.shift[i].x)
            XCTAssertLessThan(patch.cover[from], 128, "\(i % width), \(i / width)")
            XCTAssertNotEqual(Array(rgba[from * 4..<from * 4 + 3]), skin, "\(i % width), \(i / width)")
        }
        // A strip of hair over the top of a small mask takes the wall from above it, which is nearer than the wall beside the head.
        // (the hair begins at row 21 and the mask at row 27: with the margins, a dozen rows have to come from above)
        let low = whole.hiding(masked(by: 17, 17))
        let top = low.shift[23 * width + 48]
        XCTAssertEqual(top.x, 0)
        XCTAssertLessThan(top.y, -9)
        XCTAssertGreaterThan(top.y, -18)
        for x in 40...56 { XCTAssertEqual(low.shift[24 * width + x], top, "column \(x)") }
        XCTAssertEqual(source(low, rgba, 48, 23), green)
    }

    /// Nobody's skin is copied: a hand held up beside the hair is stepped over.
    func testAPieceStepsOverSkin() throws {
        let (plain, chance, _) = scene(shirt: blue)
        var (rgba, bare) = (plain, [UInt8](repeating: 0, count: width * height))
        for y in 56..<80 {
            for x in 14..<24 {
                rgba.replaceSubrange((y * width + x) * 4..<(y * width + x) * 4 + 3, with: skin)
                bare[y * width + x] = 255
            }
        }
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, skin: bare, width: width, height: height, faces: [face], hidden: masked()))
        let move = patch.shift[70 * width + 33]
        XCTAssertLessThan(move.x, -19, "\(move)")                                        // past the hand, 10 to 19 cells away
        for y in 60..<84 { XCTAssertEqual(source(patch, rgba, 33, y), green, "row \(y)") }
    }

    /// Whatever fills the hole is moved as it is: on a striped wall, every cell gets a stripe of its own row's colour.
    /// (Mirrored at the slanting edge of the hair, as it once was, the stripes came out bent.)
    func testStripesBehindTheHeadStayStraight() throws {
        let (rgba, chance, _) = scene(shirt: blue, striped: true)
        let patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face]))
        var (all, straight) = (0, 0)
        for y in 24..<84 {
            for x in 0..<width where patch.cover[y * width + x] == 255 && !(38...58).contains(x) {
                all += 1
                if source(patch, rgba, x, y) == wall(y, true) { straight += 1 }
            }
        }
        XCTAssertGreaterThan(all, 800)
        XCTAssertGreaterThan(straight * 100, all * 90, "\(straight) of \(all)")
    }

    func testVideoStaysWithWhatItDidTheLastTime() throws {
        let (rgba, chance, isHair) = scene(shirt: blue)
        let first = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face], hidden: masked()))
        // nothing changes: the same places again
        let again = try XCTUnwrap(HairPatch(rgba: rgba, chance: chance, width: width, height: height, faces: [face], hidden: masked(), before: first))
        XCTAssertEqual(again.cover, first.cover)
        XCTAssertEqual(again.shift, first.shift)
        // The hair is drawn a cell wider the next time: the pieces keep their moves (they had something to spare), so
        // the wall they show stays where it is. Laid out anew, they would have moved on by that cell.
        var wider = chance
        for y in 44...85 { for x in [27, 69] { wider[y * width + x] = 230 } }
        let grown = try XCTUnwrap(HairPatch(rgba: rgba, chance: wider, width: width, height: height, faces: [face], hidden: masked(), before: first))
        let fresh = try XCTUnwrap(HairPatch(rgba: rgba, chance: wider, width: width, height: height, faces: [face], hidden: masked()))
        XCTAssertEqual(grown.cover, fresh.cover)
        for (x, y) in [(33, 70), (63, 70), (30, 60), (66, 80)] {
            XCTAssertEqual(grown.shift[y * width + x], first.shift[y * width + x], "\(x), \(y)")
            XCTAssertNotEqual(fresh.shift[y * width + x], first.shift[y * width + x], "\(x), \(y)")
        }

        // the strands are gone the next time (the model lost them): they stay covered once or twice more, fading
        let cut = scene(shirt: blue, strands: false)
        var patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: cut.chance, width: width, height: height, faces: [face], before: first))
        XCTAssertEqual(patch.cover[80 * width + 33], 159)
        XCTAssertEqual(isHair.indices.filter { cut.isHair[$0] && patch.cover[$0] < 255 }.count, 0, "hair left uncovered")
        for _ in 0..<2 { patch = try XCTUnwrap(HairPatch(rgba: rgba, chance: cut.chance, width: width, height: height, faces: [face], before: patch)) }
        XCTAssertEqual(patch.cover[80 * width + 33], 0)

        // the head has moved 30 cells since: "where it was" moves along, nothing stays behind
        let later = scene(shirt: blue, dx: 30, strands: false)
        let moved = try XCTUnwrap(HairPatch(rgba: later.rgba, chance: later.chance, width: width, height: height, faces: [self.moved(face, by: 30)], before: first))
        XCTAssertEqual(moved.cover[80 * width + 33], 0)
        XCTAssertEqual(moved.cover[80 * width + 63], 159)                                // the left strand, 30 cells on
        XCTAssertEqual(moved.anchor, SIMD2(78, 44))
    }

    func testNobodyNoPatchAndNoHairStillNoHead() throws {
        let (rgba, _, _) = scene(shirt: blue)
        XCTAssertNil(HairPatch(rgba: rgba, chance: scene(shirt: blue).chance, width: width, height: height, faces: []))
        // a head the model finds no hair on is painted out all the same: a small mask must not leave a forehead showing
        let bald = try XCTUnwrap(HairPatch(rgba: rgba, chance: [UInt8](repeating: 0, count: width * height), width: width, height: height, faces: [face]))
        XCTAssertEqual(bald.cover[40 * width + 48], 255)
        XCTAssertEqual(bald.cover[80 * width + 33], 0)
        XCTAssertEqual(bald.cover[120 * width + 10], 0)
    }
}
