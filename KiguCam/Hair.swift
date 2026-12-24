import Foundation

/// The wearers' own heads in a photo, hair and all, and what to paint over them: the mask is a whole head, and nothing
/// of the head it stands for may show round it, neither long hair nor an ear. Works on a small copy of the photo,
/// cell by cell, top row first.
struct HairPatch: Equatable {
    let width: Int, height: Int
    /// How much of each cell is painted over, 0...255: all of it on the head, fading out around it.
    let cover: [UInt8]
    /// What is painted there. First choice: real picture from somewhere else, moved into its place as it is, neither
    /// turned nor bent. Real background and clothes keep their sharpness and grain, which no guess has. For every cell,
    /// how many cells across and down its picture comes from (not at all, outside the hole), and whether there is
    /// such a place (255) or not (0).
    let shift: [SIMD2<Float>]
    let sharp: [UInt8]
    /// What to add to the copied picture so that the pieces do not show as a patchwork: where two of them meet, each
    /// fades into the other. On a sharp bookshelf a cut between pieces hardly shows; on a soft background or a wall
    /// it shows as a crack. Red, green and blue, in linear light (1 = white).
    let tint: [SIMD3<Float>]
    /// Where the biggest of the heads is: the point between its eyes, in cells. In video the patch is a few frames
    /// old when it is used, and is moved along by as much as this point has moved since.
    let anchor: SIMD2<Float>
    /// What the whole picture looked like when the places were last laid out anew: the mean colour of each of 4 x 4
    /// parts of it. While that still holds in video, the places stay.
    let scene: [UInt8]
    /// Where there is none, a soft guess, 4 bytes a cell like the photo: the colours around, carried inwards.
    let paint: [UInt8]
    /// Where the wearers' own necks and chests show as bare skin, 0...255 a cell: what stays of them under a mask.
    /// There the picture is turned into the mask's skin colour. Empty when nothing told skin from the rest.
    let neck: [UInt8]
    /// How the colour of those necks differs from that of the cheeks above them, brightness aside: red, green and
    /// blue of the necks over those of the cheeks, when each is made as bright as the other. A neck lies in the
    /// shadow of a chin and has less blush than a cheek, so what turns the cheeks into the mask's colour would leave
    /// it greenish. 1, 1, 1 when no neck shows under a chin.
    let neckHue: SIMD3<Float>

    private static let linear: [Float] = (0..<256).map {
        let c = Float($0) / 255
        return c <= 0.04045 ? c / 12.92 : powf((c + 0.055) / 1.055, 2.4)
    }

    /// The point between the eyes of the biggest face.
    static func anchor(of faces: [FacePoints]) -> SIMD2<Float>? {
        faces.max { $0.size < $1.size }.map { SIMD2(Float($0.leftEye.x + $0.rightEye.x) / 2, Float($0.leftEye.y + $0.rightEye.y) / 2) }
    }

    /// - rgba: the small copy of the photo, sRGB, 4 bytes a cell
    /// - chance: how sure the hair model is of each cell, 0...255
    /// - person: how sure Apple's model for cutting people out of a picture is that somebody is in each cell, 0...255,
    ///   when it has run. Hair and a head are part of somebody: where nobody is, nothing is painted out.
    /// - clothes: how sure the people model is that a cell shows clothes, 0...255, when it has run. Clothes are not
    ///   painted out from the eyes down: a collar or a hood that comes up to the chin is neither hair nor head, whatever
    ///   the hair model makes of it.
    /// - skin: how sure the people model is that a cell shows bare skin, 0...255, when it has run
    /// - faces: the faces that will wear a mask, in cells of the copy
    /// - before: in video, the patch made the last time
    ///
    /// Nil when nobody wears a mask.
    init?(rgba: [UInt8], chance: [UInt8], person: [UInt8]? = nil, clothes: [UInt8]? = nil, skin bareSkin: [UInt8]? = nil, width: Int, height: Int, faces: [FacePoints], before: HairPatch? = nil) {
        let count = width * height
        guard count > 0, rgba.count == count * 4, chance.count == count, person.map({ $0.count == count }) ?? true,
              clothes.map({ $0.count == count }) ?? true, bareSkin.map({ $0.count == count }) ?? true else { return nil }

        // brightness and two colour axes (Y'CbCr): cheap, and close enough to how different two colours look
        func colour(_ i: Int) -> SIMD3<Float> {
            let (r, g, b) = (Float(rgba[i * 4]), Float(rgba[i * 4 + 1]), Float(rgba[i * 4 + 2]))
            let y = 0.299 * r + 0.587 * g + 0.114 * b
            return SIMD3(y, 0.564 * (b - y), 0.713 * (r - y))
        }

        var solid = [Bool](repeating: false, count: count)       // head and hair of any wearer, with a margin round the hair
        var isHair = solid                                        // and without
        var isSkin = [Bool](repeating: false, count: count)       // from the mouth down to the shoulders, generously: not for copying
        var bare = [Float](repeating: 0, count: count)            // how sure of a wearer's own neck or chest showing as skin
        var under: [Int] = []                                     // of those cells, the ones under a chin
        var cheekLight = SIMD4<Float>(repeating: 0)               // the wearers' cheeks: red, green and blue in linear light, summed, and how many cells
        func light(_ i: Int) -> SIMD3<Float> { SIMD3(Self.linear[Int(rgba[i * 4])], Self.linear[Int(rgba[i * 4 + 1])], Self.linear[Int(rgba[i * 4 + 2])]) }
        var largest = 0.0
        var anchor = SIMD2<Float>(repeating: 0)
        for face in faces {
            let s = face.size
            guard s.isFinite, s >= 4, s < Double(width + height) else { continue }
            let (cx, cy) = (Double(face.leftEye.x + face.rightEye.x) / 2, Double(face.leftEye.y + face.rightEye.y) / 2)
            // only around this head: other people keep their hair
            let (x0, x1) = (max(0, Int(cx - 2.4 * s)), min(width, Int(cx + 2.4 * s) + 1))
            let (y0, y1) = (max(0, Int(cy - 2.2 * s)), min(height, Int(Double(face.chin.y) + 3.2 * s) + 1))
            guard x0 < x1, y0 < y1 else { continue }
            let (xs, ys) = (x0..<x1, y0..<y1)

            // Only what is part of somebody can be hair or a head. The outline is trusted when it has this face inside
            // it (it was drawn for the picture as a whole and may have missed a small or a drawn face); a little beyond
            // it still counts, because it cuts fine hair short. Everything below asks it before painting a cell out:
            // the room behind a head stays whatever its colour and whatever the hair model makes of it.
            var body: [Bool]?
            if let person {
                func isIn(_ p: CGPoint) -> Bool {
                    let (x, y) = (Int(p.x), Int(p.y))
                    return x >= 0 && x < width && y >= 0 && y < height && person[y * width + x] >= 128
                }
                if [CGPoint(x: cx, y: cy), face.nose, face.mouth].filter(isIn).count >= 2 {
                    var near = [Bool](repeating: false, count: count)
                    var inside: [Int] = []
                    for y in ys { for i in y * width + x0..<y * width + x1 where person[i] >= 128 { near[i] = true; inside.append(i) } }
                    _ = Self.spread(&near, from: inside, steps: max(1, Int((0.1 * s).rounded())), xs, ys, width) { _ in true }
                    body = near
                }
            }
            // Clothes stay, from the eyes down, where a collar or a hood comes up beside the chin and the cheeks. (On the
            // crown the people model now and then takes hair for something worn, and there the mask covers whatever is
            // left.) A cell that both models claim is clothes: a dark collar is what the hair model gets wrong, and
            // there it is the less sure of the two. Unless the cell plainly has the look of the hair on this head and
            // of nothing that is worn: the people model takes drawn hair, a computer-made person's, for a hood.
            var worn = [Bool](repeating: false, count: count)
            if let clothes {
                // the few colours most of some cells have: of coarse boxes of colour, the mean of each that holds one in fifty of them
                func looks(of cells: [Int]) -> [SIMD3<Float>] {
                    guard cells.count >= 20 else { return [] }
                    var sums = [SIMD3<Float>](repeating: .zero, count: 8 * 22 * 22), counts = [Float](repeating: 0, count: 8 * 22 * 22)
                    for i in cells {
                        let c = colour(i)
                        let box = (min(7, Int(c.x) / 32) * 22 + min(21, max(0, Int((c.y + 132) / 12)))) * 22 + min(21, max(0, Int((c.z + 132) / 12)))
                        sums[box] += c
                        counts[box] += 1
                    }
                    return counts.indices.filter { counts[$0] * 50 >= Float(cells.count) }.map { sums[$0] / counts[$0] }
                }
                // how far a colour is from the nearest of some: 1 is forty steps of brightness, or ten of colour
                func gap(_ c: SIMD3<Float>, to looks: [SIMD3<Float>]) -> Float {
                    looks.reduce(.infinity) {
                        let d = (c - $1) / SIMD3(40, 10, 10)
                        return min($0, (d * d).sum())
                    }
                }
                var hairy: [Int] = [], clothed: [Int] = []          // what each model has to itself: the hair on the head, the clothes under it
                for y in ys {
                    for i in y * width + x0..<y * width + x1 {
                        if Double(y) < cy { if chance[i] >= 153, clothes[i] < 128 { hairy.append(i) } } else if clothes[i] >= 128, chance[i] < 128 { clothed.append(i) }
                    }
                }
                let (hairLooks, clothesLooks) = (looks(of: hairy), looks(of: clothed))
                for i in min(height, max(0, Int(cy.rounded(.up)))) * width..<count where clothes[i] >= 128 {
                    worn[i] = true
                    guard chance[i] >= 128, !hairLooks.isEmpty, !clothesLooks.isEmpty else { continue }
                    // (plainly: well off every colour that is worn, further off still where the people model is the
                    // surer of the two, and three times as near to one of the hair's)
                    let (toClothes, toHair) = (gap(colour(i), to: clothesLooks), gap(colour(i), to: hairLooks))
                    worn[i] = toClothes <= (chance[i] >= clothes[i] ? 2 : 9) || toClothes <= 9 * toHair
                }
            }
            // Somebody's hair or head: not the room, and not their clothes.
            func isSomebody(_ i: Int) -> Bool { (body?[i] ?? true) && !worn[i] }

            // The throat stays as it is, whatever the model makes of it: the mask stands on it, and it shows under every
            // mask. The shadow under a chin and a dark collar are half believed to be hair, and a neck with bites out
            // of it, filled with pieces of jacket, is far worse than a strand of hair left lying on it. From the chin
            // down, as wide as a neck, by where it is and not by its colour.
            let neck = (Double(face.chin.x) + cx) / 2
            func isThroat(_ i: Int) -> Bool {
                let (dx, dy) = (abs(Double(i % width) - neck), Double(i / width) - Double(face.chin.y))
                return dy > -0.1 * s && dy < 1.5 * s && dx < 0.42 * s
            }
            // Only hair goes, never the room behind it. A cell is hair where the model itself says so: more likely hair
            // than not. What it only half believes is a shadow, a collar or a dark coat on a hanger as often as it is
            // hair, and a room with pieces painted out of it is far worse than a strand left over (the mask's own hair
            // hides most of those). Out to the sides of the head, where hair seldom is, the model has to be sure.
            func isNear(_ i: Int) -> Bool {
                let (dx, dy) = (abs(Double(i % width) - cx) / s, (Double(i / width) - cy) / s)
                return dx < (dy < 1 ? 1.05 : 1.45)
            }
            func isBelieved(_ i: Int) -> Bool { chance[i] >= (isNear(i) ? 128 : 153) && !isThroat(i) && isSomebody(i) }
            // Sure hair on and round the head, and from there through everything the model calls hair.
            var mine = [Bool](repeating: false, count: count)
            var sure: [Int] = []
            for y in ys { for x in xs where chance[y * width + x] >= 153 && isNear(y * width + x) && isBelieved(y * width + x) { sure.append(y * width + x) } }
            if sure.count < max(4, Int(0.05 * s * s)) { sure = [] }             // a few stray cells are no hair
            sure.forEach { mine[$0] = true }
            var hair = sure + Self.spread(&mine, from: sure, steps: .max, xs, ys, width, where: isBelieved)

            // (Strand ends the model has lost were once followed on by their colour. A dark wall, a shelf or a picture
            // frame beside dark hair has that colour too, so that is gone: the room stays, and a strand end may.)
            var skin = SIMD3<Float>(repeating: 0), cheeks: Float = 0
            for eye in [face.leftEye, face.rightEye] {
                let (x, y) = (Int((eye.x + face.mouth.x) / 2), Int((eye.y + face.mouth.y) / 2))
                guard xs.contains(x), ys.contains(y) else { continue }
                skin += colour(y * width + x)
                cheeks += 1
            }
            skin /= max(cheeks, 1)
            func skinGap(_ c: SIMD3<Float>) -> Float {
                let d = (c - skin) / SIMD3(40, 10, 10)
                return cheeks == 0 ? .infinity : (d * d).sum()
            }

            // The head that goes (below) leaves the chin and the neck: from the mouth down and a little wider than a
            // neck, by where it is and not by its colour (a wall or a jumper can have the colour of skin).
            func isNeck(_ i: Int) -> Bool {
                let (dx, dy) = (abs(Double(i % width) - neck), Double(i / width) - Double(face.chin.y))
                return dy > -0.5 * s && dy < 0.9 * s && dx < (dy < 0 ? 0.5 : 0.65) * s
            }
            // A margin round the hair, for the strands at its edge. Not over the skin of the neck: there the hair
            // ends at a clear line, and a margin would cut a jagged strip off the neck.
            hair.forEach { isHair[$0] = true }
            hair += Self.spread(&mine, from: hair, steps: max(2, Int((0.07 * s).rounded())), 0..<width, 0..<height, width) {
                !isThroat($0) && isSomebody($0) && !(isNeck($0) && skinGap(colour($0)) < 2.5)
            }
            // The head itself goes as well, or a mask smaller than the head would leave ears and a forehead showing
            // round it: the skull, and what has the colour of skin close round it (an ear, seen from the side).
            // (A head that is turned has its middle behind the face: three times as far from between the eyes as
            // the nose is from there, the other way. Or the ear at the back would be left over.)
            let middle = cx - max(-0.45 * s, min(0.45 * s, 3 * (Double(face.nose.x) - cx)))
            var head: [Int] = []
            for y in ys {
                for i in y * width + x0..<y * width + x1 where !isNeck(i) && isSomebody(i) {
                    let (dx, dy) = ((Double(i % width) - middle) / (0.85 * s), (Double(y) - cy - 0.05 * s) / (1.1 * s))
                    if dx * dx + dy * dy < 1 { head.append(i) }
                }
            }
            head.forEach { mine[$0] = true }
            head += Self.spread(&mine, from: head, steps: max(1, Int((0.3 * s).rounded())), xs, y0..<max(y0, min(y1, Int(face.chin.y))), width) {
                !isNeck($0) && isSomebody($0) && skinGap(colour($0)) < 2.5
            }
            (hair + head).forEach { solid[$0] = true }
            // The wearer's own neck and chest, where the people model sees bare skin: from the mouth down (above it
            // the mask is) and no further out than shoulders go.
            if let bareSkin {
                let rows = max(0, Int(face.mouth.y))..<max(0, min(height, Int(Double(face.chin.y) + 2.4 * s) + 1))
                let columns = max(0, Int(neck - 1.7 * s))..<max(0, min(width, Int(neck + 1.7 * s) + 1))
                for y in rows {
                    for i in y * width + columns.lowerBound..<y * width + columns.upperBound where bareSkin[i] >= 128 {
                        bare[i] = max(bare[i], Float(bareSkin[i]) / 255)
                        if Double(y) > Double(face.chin.y) { under.append(i) }
                    }
                }
                // (the cheeks as the light on the face is measured: halfway from each eye to the mouth)
                let reach = max(1, Int(s * 0.10))
                for eye in [face.leftEye, face.rightEye] {
                    let (x, y) = (Int((eye.x + face.mouth.x) / 2), Int((eye.y + face.mouth.y) / 2))
                    for v in (y - reach..<y + reach + 1).clamped(to: 0..<height) { for u in (x - reach..<x + reach + 1).clamped(to: 0..<width) { cheekLight += SIMD4(light(v * width + u), 1) } }
                }
            }
            head.forEach { isHair[$0] = true }
            if s > largest { (largest, anchor) = (s, SIMD2(Float(cx), Float(cy))) }
            for y in ys { for i in y * width + x0..<y * width + x1 where isNeck(i) { isSkin[i] = true } }
        }
        guard largest > 0 else { return nil }
        // (what is painted out is no skin any more; a soft edge, as the cover has)
        let shown = under.filter { !solid[$0] }
        var hue = SIMD3<Float>(repeating: 1)
        if shown.count >= 12, cheekLight.w > 0 {
            func evened(_ c: SIMD3<Float>) -> SIMD3<Float>? {
                let bright = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
                return bright > 0.002 && c.min() > 0.0005 ? c / bright : nil
            }
            if let necks = evened(shown.reduce(SIMD3<Float>(repeating: 0)) { $0 + light($1) } / Float(shown.count)), let faces = evened(SIMD3(cheekLight.x, cheekLight.y, cheekLight.z) / cheekLight.w) {
                hue = (necks / faces).clamped(lowerBound: SIMD3(repeating: 0.6), upperBound: SIMD3(repeating: 1.6))      // (further off than that, it is no skin that was measured)
            }
        }
        neckHue = hue
        self.neck = bareSkin == nil ? [] : Self.blurred(bare.indices.map { solid[$0] ? 0 : bare[$0] }, width, height, reach: 1).map { UInt8(max(0, min(255, $0 * 255 + 0.5))) }

        // A narrow soft edge only: across it the picture and what is painted over it show both at once.
        let soft = Self.blurred(solid.map { $0 ? Float(1) : 0 }, width, height, reach: 1)
        // (the soft edge must not thin the cover on the hair itself, where the margin was held back)
        var cover = soft.indices.map { isHair[$0] ? 255 : UInt8(max(0, min(255, soft[$0] * 255 + 0.5))) }
        // Video: the model draws the edge of the hair a little differently every time. What was covered the last time
        // stays covered once or twice more: too much cover only fills in some more background, too little flickers.
        // "Where it was" moves with the head. The places the cells took do not: the wall behind stays where it is
        // when a head moves in front of it, so what stands in for the wall stays as well.
        var stay: [Int32]?
        if let before, before.width == width, before.height == height {
            let moved = (anchor - before.anchor).rounded(.toNearestOrAwayFromZero), (dx, dy) = (Int(moved.x), Int(moved.y))
            for y in max(0, dy)..<min(height, height + dy) {
                for x in max(0, dx)..<min(width, width + dx) {
                    let (i, was) = (y * width + x, (y - dy) * width + x - dx)
                    if before.cover[was] >= 147 { cover[i] = max(cover[i], UInt8(Int(before.cover[was]) * 5 / 8)) }
                }
            }
            stay = (0..<count).map { i -> Int32 in
                guard before.cover[i] >= 128, before.sharp[i] > 0 else { return -1 }
                return Int32(i + Int(before.shift[i].y) * width + Int(before.shift[i].x))
            }
        }
        // Another room, or the light switched on: then last time's places are no guide. (A shaking hand or a head
        // that moves changes little about a sixteenth of the picture taken as a whole.)
        var scene = [UInt8](repeating: 0, count: 48)
        for part in 0..<16 {
            let (xs, ys) = (part % 4 * width / 4..<(part % 4 + 1) * width / 4, part / 4 * height / 4..<(part / 4 + 1) * height / 4)
            var sum = SIMD3<Int>(repeating: 0)
            for y in ys { for x in xs { sum &+= SIMD3(Int(rgba[(y * width + x) * 4]), Int(rgba[(y * width + x) * 4 + 1]), Int(rgba[(y * width + x) * 4 + 2])) } }
            for c in 0..<3 { scene[part * 3 + c] = UInt8(sum[c] / max(1, xs.count * ys.count)) }
        }
        if let before, stay != nil {
            if zip(scene, before.scene).reduce(0, { $0 + abs(Int($1.0) - Int($1.1)) }) > 48 * 20 { stay = nil } else { scene = before.scene }
        }
        // The soft guess: everything not painted over carried inwards, skin only as a last resort.
        let weight: [Float] = (0..<count).map { cover[$0] >= 128 ? 0 : isSkin[$0] ? 0.04 : 1 }
        let paint = Self.filled(rgba, width, height, weight: weight)
        // The real thing: for every cell that is mostly painted over, a place in the rest of the picture that fits there.
        // Never skin: where hair hangs across the neck it is not known how much of it lies in front of the neck and
        // how much beside it, and a neck that comes out a little slim is better than one with a lump on it.
        let hole = cover.map { $0 >= 128 }
        let from = Self.pieces(paint, width, height, hole: hole, skin: isSkin, unit: Float(largest), before: stay)
        self.width = width
        self.height = height
        self.cover = cover
        self.paint = paint
        self.anchor = anchor
        self.scene = scene
        shift = (0..<count).map { i in
            let q = Int(from[i])
            return q < 0 ? .zero : SIMD2(Float(q % width - i % width), Float(q / width - i / width))
        }
        sharp = (0..<count).map { hole[$0] && from[$0] < 0 ? 0 : 255 }       // what is not in the hole is its own place
        tint = Self.faded(rgba, from, hole: hole, skin: isSkin, width, height, reach: max(1, Int((0.15 * largest).rounded())))
    }

    private static func spread(_ taken: inout [Bool], from front: [Int], steps: Int, _ xs: Range<Int>, _ ys: Range<Int>, _ width: Int, where may: (Int) -> Bool) -> [Int] {
        let around = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
        var (edge, all, step) = (front, [Int](), 0)
        while !edge.isEmpty, step < steps {
            var next: [Int] = []
            for i in edge {
                let (x, y) = (i % width, i / width)
                for (dx, dy) in around where xs.contains(x + dx) && ys.contains(y + dy) {
                    let j = (y + dy) * width + x + dx
                    if !taken[j], may(j) {
                        taken[j] = true
                        next.append(j)
                    }
                }
            }
            all += next
            edge = next
            step += 1
        }
        return all
    }

    /// The small picture at one size, for `pieces`.
    private struct Level {
        let width: Int, height: Int
        var colour: [Int32]                                               // 3 a cell
        var hole: [Bool], skin: [Bool]

        /// The same at half the size. What is partly hole is hole: only what is real all through counts as real.
        var halved: Level {
            let (w, h) = ((width + 1) / 2, (height + 1) / 2)
            var half = Level(width: w, height: h, colour: [Int32](repeating: 0, count: w * h * 3), hole: [Bool](repeating: false, count: w * h), skin: [Bool](repeating: false, count: w * h))
            for y in 0..<h {
                for x in 0..<w {
                    var (sum, n) = (SIMD3<Int32>(repeating: 0), Int32(0))
                    let o = y * w + x
                    for i in [0, 1, width, width + 1].map({ 2 * y * width + 2 * x + $0 }) where i / width < height && i % width >= 2 * x {
                        sum &+= SIMD3(colour[i * 3], colour[i * 3 + 1], colour[i * 3 + 2])
                        n += 1
                        if hole[i] { half.hole[o] = true }
                        if skin[i] { half.skin[o] = true }
                    }
                    for c in 0..<3 { half.colour[o * 3 + c] = sum[c] / max(n, 1) }
                }
            }
            return half
        }
    }

    /// For every cell of the hole, the number of a cell in the rest of the picture to take its place: the hole is
    /// filled with whole pieces of the real picture, each moved as it is. -1 for every other cell, and where nothing
    /// can be found.
    ///
    /// Nothing is mirrored, stretched or bent, so a shelf stays straight and a clock is not drawn twice beside itself.
    /// The hole is filled from its edge inwards, cell by cell, the way textures are grown (Efros and Leung 1999,
    /// Ashikhmin 2001): a cell takes the place whose surroundings look most like what already lies round the cell,
    /// and if it can, the place next to the one its neighbour took, so the pieces get big. First on a very small copy
    /// of the picture, where the whole hole is a few cells wide, then on larger and larger ones, which only have to
    /// set the small answer right.
    ///
    /// - picture: 4 bytes a cell
    /// - skin: real picture that is not for copying, and not for judging a place by: the neck beside the hole
    /// - unit: the size of a face, in cells
    /// - before: in video, the answer for the frame before, to stay with where it still fits
    private static func pieces(_ picture: [UInt8], _ width: Int, _ height: Int, hole: [Bool], skin: [Bool], unit: Float, before: [Int32]?) -> [Int32] {
        let reach = 3                                                     // a cell is judged by the 7 x 7 cells round it
        // What a place costs besides how badly it fits, counted like the fit: in squared steps of colour (of 255).
        let (tollAcross, tollDown): (Float, Float) = (40, 160)            // being one face away: sideways or above, and below (the shoulders)
        let apart: Float = 100                                            // every neighbour whose place is not next to it
        let missing: Float = 100                                          // having nothing round it to go by
        let (tight, thick, plain): (Float, Float, Float) = (2000, 0.25, 60) // lying nearer the hole than a quarter of a face, where there is pattern
        let loyal: Float = 300                                            // (off) for the place it had the last time, in video
        let slow: Int32 = 3
        let climbs = 2                                                    // looks round the best place for a better one
        var levels = [Level(width: width, height: height, colour: (0..<width * height * 3).map { Int32(picture[$0 / 3 * 4 + $0 % 3]) }, hole: hole, skin: skin)]
        // Video: while most of the hole can keep the places it had, nothing is laid out anew. The cells keep them,
        // and the few that cannot (the head has moved over them) join their neighbours. Laid out anew every time,
        // the filling would be a different one every time, and flicker.
        var kept = 0
        if let before { kept = (0..<width * height).filter { hole[$0] && before[$0] >= 0 && !hole[Int(before[$0])] }.count }
        let isSettled = kept * 10 >= hole.filter { $0 }.count * 7
        while !isSettled, let last = levels.last, min(last.width, last.height) >= 48, levels.count < 5 { levels.append(last.halved) }

        var from: [Int32] = []                                            // the answer at the size before
        var (fromWidth, fromHeight) = (0, 0)
        for (depth, level) in levels.enumerated().reversed() {
            let (w, h) = (level.width, level.height), count = w * h
            let size = max(1, unit / Float(1 << depth))                   // a face, in cells of this size
            // In which order: from the edge of the hole inwards, and from the sides three times as fast as from above
            // and below. What lies behind a head is most like what lies beside it; below are the shoulders.
            var far = (0..<count).map { !level.hole[$0] && !level.skin[$0] ? Int32(0) : Int32.max / 2 }
            for i in 0..<count where far[i] > 0 {
                let (x, y) = (i % w, i / w)
                if x > 0 { far[i] = min(far[i], far[i - 1] + 1) }
                if y > 0 { far[i] = min(far[i], far[i - w] + slow) }
            }
            for i in (0..<count).reversed() where far[i] > 0 {
                let (x, y) = (i % w, i / w)
                if x < w - 1 { far[i] = min(far[i], far[i + 1] + 1) }
                if y < h - 1 { far[i] = min(far[i], far[i + w] + slow) }
            }
            let order = (0..<count).filter { level.hole[$0] && far[$0] < Int32.max / 2 }.sorted { far[$0] != far[$1] ? far[$0] < far[$1] : $0 < $1 }
            if order.isEmpty { continue }
            // How far every real cell lies from the hole. A place right beside the hole serves one cell and no more:
            // the next cell inwards would need the place beside it, which is hole. Copied from there, the edge of the
            // hole is smeared across it. A place well away serves a whole piece, so such places are preferred.
            var room = level.hole.map { $0 ? Int32(0) : Int32.max / 2 }
            for i in 0..<count where room[i] > 0 {
                if i % w > 0 { room[i] = min(room[i], room[i - 1] + 1) }
                if i >= w { room[i] = min(room[i], room[i - w] + 1) }
            }
            for i in (0..<count).reversed() where room[i] > 0 {
                if i % w < w - 1 { room[i] = min(room[i], room[i + 1] + 1) }
                if i < count - w { room[i] = min(room[i], room[i + w] + 1) }
            }
            let enough = max(2, thick * size)
            // For every cell of the hole, how many cells it is to the first real one on either side in its row, and above it.
            var (toLeft, toRight, toTop) = ([Int32](repeating: 0, count: count), [Int32](repeating: 0, count: count), [Int32](repeating: 0, count: count))
            for i in 0..<count where level.hole[i] {
                toLeft[i] = i % w > 0 ? toLeft[i - 1] + 1 : Int32(w)
                toTop[i] = i >= w ? toTop[i - w] + 1 : Int32(h)
            }
            for i in (0..<count).reversed() where level.hole[i] { toRight[i] = i % w < w - 1 ? toRight[i + 1] + 1 : Int32(w) }
            let steps = [0, Int(enough / 2), Int(enough), Int(2 * enough)]

            var colour = level.colour                                     // filled in as it goes
            var isThere = level.hole.map { !$0 }
            var took = [Int32](repeating: -1, count: count)
            let (across, down) = (tollAcross / size, tollDown / size)
            level.colour.withUnsafeBufferPointer { real in
                colour.withUnsafeMutableBufferPointer { colour in
                    for c in order {
                        let (x, y) = (c % w, c / w)
                        var (best, least) = (-1, Float.infinity)
                        // How much goes on round this cell. On a plain wall the nearest place is the best one, and a
                        // smear cannot be seen; a pattern or an edge has to come in whole pieces from further away.
                        var (mean, square, seen) = (SIMD3<Float>(repeating: 0), Float(0), Float(0))
                        for dy in -reach...reach where y + dy >= 0 && y + dy < h {
                            for dx in -reach...reach where x + dx >= 0 && x + dx < w {
                                let t = c + dy * w + dx
                                guard isThere[t], !level.skin[t] else { continue }
                                let v = SIMD3(Float(colour[t * 3]), Float(colour[t * 3 + 1]), Float(colour[t * 3 + 2]))
                                mean += v
                                square += (v * v).sum()
                                seen += 1
                            }
                        }
                        let rough = seen > 0 ? max(0, square / seen - (mean * mean).sum() / (seen * seen)) / 3 : 0
                        let narrow = tight * min(1, rough / plain)
                        // How well the place q would do here: how much its surroundings differ from what lies round
                        // this cell so far, plus what a far place and a break with the neighbours cost.
                        func take(_ qx: Int, _ qy: Int, bonus: Float = 0) {
                            guard qx >= 0, qx < w, qy >= 0, qy < h else { return }
                            let q = qy * w + qx
                            guard q != best, !level.hole[q], !level.skin[q] else { return }
                            var cost = across * Float(abs(qx - x)) + (qy < y ? across : down) * Float(abs(qy - y)) + narrow * max(0, 1 - Float(room[q]) / enough) - bonus
                            guard cost < least else { return }
                            var (sum, n, lost) = (Int32(0), Int32(0), Int32(0))
                            for dy in -reach...reach where y + dy >= 0 && y + dy < h {
                                for dx in -reach...reach where x + dx >= 0 && x + dx < w {
                                    let t = c + dy * w + dx
                                    guard isThere[t], !level.skin[t] else { continue }                  // skin beside the hole is not there to be matched
                                    let (sx, sy) = (qx + dx, qy + dy)
                                    guard sx >= 0, sx < w, sy >= 0, sy < h, !level.hole[sy * w + sx] else { lost += 1; continue }
                                    n += 1
                                    let (a, b) = (t * 3, (sy * w + sx) * 3)
                                    let (d0, d1, d2) = (colour[a] - real[b], colour[a + 1] - real[b + 1], colour[a + 2] - real[b + 2])
                                    sum += d0 * d0 + d1 * d1 + d2 * d2
                                }
                            }
                            if n > 0 { cost += Float(sum) / Float(3 * n) }
                            cost += missing * Float(lost) / Float(max(1, n + lost))       // little to go by is no good sign
                            for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] where x + dx >= 0 && x + dx < w && y + dy >= 0 && y + dy < h {
                                let near = Int(took[c + dy * w + dx])
                                if near >= 0, near - (dy * w + dx) != q { cost += apart }
                            }
                            if cost < least { (best, least) = (q, cost) }
                        }
                        // the place next to the one a neighbour took
                        for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] where x + dx >= 0 && x + dx < w && y + dy >= 0 && y + dy < h {
                            let near = Int(took[c + dy * w + dx])
                            if near >= 0 { take(near % w - dx, near / w - dy) }
                        }
                        // Video: the place it had the last time. While the hole as a whole keeps its places, a cell
                        // keeps its own without asking: if one gave way to a better fit, its neighbours would no longer
                        // fit it, and the whole piece would give way after it, time and again.
                        if depth == 0, let q = before?[c], q >= 0 {
                            if isSettled, !level.hole[Int(q)], !level.skin[Int(q)] {
                                took[c] = q
                                isThere[c] = true
                                for k in 0..<3 { colour[c * 3 + k] = real[Int(q) * 3 + k] }
                                continue
                            }
                            take(Int(q) % w, Int(q) / w, bonus: loyal)
                        }
                        // straight across from the nearest real picture on either side
                        for more in steps {
                            take(x - Int(toLeft[c]) - more, y)
                            take(x + Int(toRight[c]) + more, y)
                        }
                        // and straight down from well above the hole: a curtain or a door frame goes on downwards
                        // (never up from below, where the shoulders are)
                        for more in steps.suffix(2) { take(x, y - Int(toTop[c]) - more) }
                        if from.isEmpty {
                            // the smallest size: any place at all
                            if !isSettled { for q in 0..<count where !level.hole[q] { take(q % w, q / w) } }
                        } else {
                            // the place found at the size before, give or take a cell
                            let q = Int(from[min(y / 2, fromHeight - 1) * fromWidth + min(x / 2, fromWidth - 1)])
                            if q >= 0 {
                                let (qx, qy) = (2 * (q % fromWidth) + x % 2, 2 * (q / fromWidth) + y % 2)
                                for dy in -1...1 { for dx in -1...1 { take(qx + dx, qy + dy) } }
                            }
                        }
                        if best < 0 {
                            // nothing so far: the nearest place in the same row, then in the same column
                            for by in [1, w] {
                                var step = 1
                                while best < 0, step < max(w, h) {
                                    for q in [c - step * by, c + step * by] where q >= 0 && q < count && (by == w || q / w == y) { take(q % w, q / w) }
                                    step += 1
                                }
                            }
                        }
                        guard best >= 0 else { continue }
                        // and a look round the best place: one cell further may fit better still (a slanting line does
                        // not go on straight across)
                        for _ in 0..<climbs {
                            let (bx, by) = (best % w, best / w)
                            take(bx - 1, by); take(bx + 1, by); take(bx, by - 1); take(bx, by + 1)
                            if best == by * w + bx { break }
                        }
                        took[c] = Int32(best)
                        isThere[c] = true
                        for k in 0..<3 { colour[c * 3 + k] = real[best * 3 + k] }
                    }
                }
            }
            (from, fromWidth, fromHeight) = (took, w, h)
        }
        guard fromWidth == width, fromHeight == height else { return [Int32](repeating: -1, count: width * height) }
        return from
    }

    /// Where pieces meet. Every cell of the hole up to `reach` cells away says what would lie here if its own piece
    /// went on this far; the average of what they say, less what does lie here, is the answer. Inside a piece that
    /// is nothing at all, and where two pieces go on into each other alike (the folds of a curtain) as well; where
    /// they differ, each fades into the other over that distance.
    static func faded(_ picture: [UInt8], _ from: [Int32], hole: [Bool], skin: [Bool], _ width: Int, _ height: Int, reach: Int) -> [SIMD3<Float>] {
        let count = width * height
        func light(_ i: Int) -> SIMD3<Float> { SIMD3(linear[Int(picture[i * 4])], linear[Int(picture[i * 4 + 1])], linear[Int(picture[i * 4 + 2])]) }
        let step = reach > 6 ? 2 : 1                                         // a photo's cells are many: every other one says enough
        let most: Float = 0.1                                                 // a bigger difference than this is the edge of something, and stays
        var tint = [SIMD3<Float>](repeating: .zero, count: count)
        for c in 0..<count where hole[c] && from[c] >= 0 {
            let (x, y) = (c % width, c / width)
            var (sum, said) = (SIMD3<Float>(repeating: 0), Float(0))
            for dy in stride(from: -reach, through: reach, by: step) where y + dy >= 0 && y + dy < height {
                for dx in stride(from: -reach, through: reach, by: step) where x + dx >= 0 && x + dx < width {
                    let near = c + dy * width + dx
                    guard hole[near], from[near] >= 0 else { continue }
                    // The place this cell would have, had it moved as that one did. Where there is no picture
                    // (a piece taken from right beside the hole cannot go on into it): what that cell itself shows.
                    let (qx, qy) = (Int(from[near]) % width - dx, Int(from[near]) / width - dy)
                    let isReal = qx >= 0 && qx < width && qy >= 0 && qy < height && !hole[qy * width + qx] && !skin[qy * width + qx]
                    sum += light(isReal ? qy * width + qx : Int(from[near]))
                    said += 1
                }
            }
            guard said > 0 else { continue }
            let more = sum / said - light(Int(from[c]))
            let big = max(abs(more.x), abs(more.y), abs(more.z)) / most
            tint[c] = more / (1 + big * big)
        }
        return tint
    }

    /// Soft edges: every cell becomes the average of the cells up to `reach` away, sideways and then up and down, twice.
    private static func blurred(_ cells: [Float], _ width: Int, _ height: Int, reach: Int) -> [Float] {
        var (now, next) = (cells, cells)
        let part = 1 / Float(2 * reach + 1)
        for _ in 0..<2 {
            for (count, step, lines, other) in [(width, 1, height, width), (height, width, width, 1)] {
                now.withUnsafeBufferPointer { from in
                    next.withUnsafeMutableBufferPointer { to in
                        for line in 0..<lines {
                            let start = line * other
                            var sum: Float = 0
                            for k in -reach..<count + reach {
                                if k + reach < count { sum += from[start + (k + reach) * step] }
                                if k - reach - 1 >= 0 { sum -= from[start + (k - reach - 1) * step] }
                                if k >= 0, k < count { to[start + k * step] = sum * part }
                            }
                        }
                    }
                }
                swap(&now, &next)
            }
        }
        return now
    }

    /// Fills the cells of weight 0 from the cells around them: nearby ones first, and where there are none nearby,
    /// from further and further away (the picture is halved again and again, and the gaps are read from the smaller ones).
    private static func filled(_ rgba: [UInt8], _ width: Int, _ height: Int, weight: [Float]) -> [UInt8] {
        struct Level { let width: Int, height: Int; var cells: [Float] }   // colour times weight, and weight
        // Hair hangs down, so what is behind it is more like what is beside it than what is above or below it:
        // three cells side by side count as one, which makes "beside" three times as near.
        let wide = 3
        var first = Level(width: (width + wide - 1) / wide, height: height, cells: [])
        first.cells = [Float](repeating: 0, count: first.width * height * 4)
        first.cells.withUnsafeMutableBufferPointer { cells in
            for y in 0..<height {
                for x in 0..<width {
                    let i = y * width + x, to = (y * first.width + x / wide) * 4, w = weight[i] / Float(wide)
                    guard w > 0 else { continue }
                    for c in 0..<3 { cells[to + c] += Float(rgba[i * 4 + c]) * w }
                    cells[to + 3] += w
                }
            }
        }
        var levels = [first]
        while let last = levels.last, last.width > 1 || last.height > 1 {
            var half = Level(width: (last.width + 1) / 2, height: (last.height + 1) / 2, cells: [])
            half.cells = [Float](repeating: 0, count: half.width * half.height * 4)
            last.cells.withUnsafeBufferPointer { from in
                half.cells.withUnsafeMutableBufferPointer { to in
                    for y in 0..<last.height {
                        for x in 0..<last.width {
                            let (i, o) = ((y * last.width + x) * 4, ((y / 2) * half.width + x / 2) * 4)
                            for c in 0..<4 { to[o + c] += from[i + c] / 4 }
                        }
                    }
                }
            }
            levels.append(half)
        }

        var below: [Float] = []                                          // the answer so far, one size smaller
        var (belowWidth, belowHeight) = (1, 1)
        for level in levels.reversed() {
            var now = [Float](repeating: 0, count: level.width * level.height * 3)
            let isSmallest = below.isEmpty                                // the smallest picture has nothing further to ask
            if isSmallest { below = [0, 0, 0] }
            level.cells.withUnsafeBufferPointer { cells in
                below.withUnsafeBufferPointer { below in
                    now.withUnsafeMutableBufferPointer { now in
                        for y in 0..<level.height {
                            let fy = max(0, Float(y) / 2 - 0.25), y0 = min(Int(fy), belowHeight - 1), y1 = min(y0 + 1, belowHeight - 1), ty = fy - Float(y0)
                            for x in 0..<level.width {
                                let fx = max(0, Float(x) / 2 - 0.25), x0 = min(Int(fx), belowWidth - 1), x1 = min(x0 + 1, belowWidth - 1), tx = fx - Float(x0)
                                let i = (y * level.width + x) * 4, w = cells[i + 3]
                                let own = isSmallest ? 1 : min(1, w * 6)         // a little of the real thing nearby beats a guess from far away
                                for c in 0..<3 {
                                    let top = below[(y0 * belowWidth + x0) * 3 + c] * (1 - tx) + below[(y0 * belowWidth + x1) * 3 + c] * tx
                                    let bottom = below[(y1 * belowWidth + x0) * 3 + c] * (1 - tx) + below[(y1 * belowWidth + x1) * 3 + c] * tx
                                    let far = top * (1 - ty) + bottom * ty
                                    now[(y * level.width + x) * 3 + c] = w > 0 ? cells[i + c] / w * own + far * (1 - own) : far
                                }
                            }
                        }
                    }
                }
            }
            (below, belowWidth, belowHeight) = (now, level.width, level.height)
        }
        var paint = rgba
        for y in 0..<height {
            for x in 0..<width where weight[y * width + x] == 0 {
                let fx = max(0, (Float(x) + 0.5) / Float(wide) - 0.5), x0 = min(Int(fx), belowWidth - 1), x1 = min(x0 + 1, belowWidth - 1), tx = fx - Float(x0)
                for c in 0..<3 {
                    let v = below[(y * belowWidth + x0) * 3 + c] * (1 - tx) + below[(y * belowWidth + x1) * 3 + c] * tx
                    paint[(y * width + x) * 4 + c] = UInt8(max(0, min(255, v + 0.5)))
                }
            }
        }
        return paint
    }
}
