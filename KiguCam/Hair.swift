import Foundation

/// The wearers' own heads in a photo, hair and all, and what to paint over them: the mask is a whole head, and nothing
/// of the head it stands for may show round it, neither long hair nor an ear. Works on a small copy of the photo,
/// cell by cell, top row first.
struct HairPatch: Equatable {
    let width: Int, height: Int
    /// How much of each cell is painted over, 0...255: all of it on the head, fading out around it.
    let cover: [UInt8]
    /// What is painted there: real picture from beside the hole, or from above it, moved into its place as it is,
    /// neither turned nor stretched nor softened. Real background and clothes keep their sharpness and grain, which no
    /// guess has. For every cell, how many cells across and down its picture comes from (not at all, outside the hole).
    private(set) var shift: [SIMD2<Float>]
    /// Where the biggest of the heads is: the point between its eyes, in cells. In video the patch is a few frames
    /// old when it is used, and is moved along by as much as this point has moved since.
    let anchor: SIMD2<Float>
    /// Where the wearers' own necks and chests show as bare skin, 0...255 a cell: what stays of them under a mask.
    /// There the picture is turned into the mask's skin colour. Empty when nothing told skin from the rest.
    let neck: [UInt8]
    /// How the colour of those necks differs from that of the cheeks above them, brightness aside: red, green and
    /// blue of the necks over those of the cheeks, when each is made as bright as the other. A neck lies in the
    /// shadow of a chin and has less blush than a cheek, so what turns the cheeks into the mask's colour would leave
    /// it greenish. 1, 1, 1 when no neck shows under a chin.
    let neckHue: SIMD3<Float>

    /// What laying the pieces out again takes (`hiding`): real picture that is not for copying, and for every wearer
    /// the middle between the eyes and the size of the face, in cells.
    private let skin: [Bool]
    private let heads: [SIMD3<Float>]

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
    /// - hidden: how much of each cell the masks will hide, 0...255, when that is known. What they hide only has to
    ///   be painted out somehow; what shows round them is laid out with care (`places`).
    /// - before: in video, the patch made the last time
    ///
    /// Nil when nobody wears a mask.
    init?(rgba: [UInt8], chance: [UInt8], person: [UInt8]? = nil, clothes: [UInt8]? = nil, skin bareSkin: [UInt8]? = nil, width: Int, height: Int, faces: [FacePoints],
          hidden: [UInt8]? = nil, before: HairPatch? = nil) {
        let count = width * height
        guard count > 0, rgba.count == count * 4, chance.count == count, person.map({ $0.count == count }) ?? true,
              clothes.map({ $0.count == count }) ?? true, bareSkin.map({ $0.count == count }) ?? true, hidden.map({ $0.count == count }) ?? true else { return nil }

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
        var heads: [SIMD3<Float>] = []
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
                    worn[i] = toClothes <= (chance[i] >= clothes[i] ? 2 : 4) || toClothes <= 9 * toHair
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
            heads.append(SIMD3(Float(cx), Float(cy), Float(s)))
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
        // "Where it was" moves with the head.
        if let before, before.width == width, before.height == height {
            let moved = (anchor - before.anchor).rounded(.toNearestOrAwayFromZero), (dx, dy) = (Int(moved.x), Int(moved.y))
            for y in max(0, dy)..<min(height, height + dy) {
                for x in max(0, dx)..<min(width, width + dx) {
                    let (i, was) = (y * width + x, (y - dy) * width + x - dx)
                    if before.cover[was] >= 147 { cover[i] = max(cover[i], UInt8(Int(before.cover[was]) * 5 / 8)) }
                }
            }
        }
        // Nobody's skin is for copying: not the wearers' necks, by where they are, and not what the people model sees of anybody.
        if let bareSkin { for i in 0..<count where bareSkin[i] >= 128 { isSkin[i] = true } }
        self.width = width
        self.height = height
        self.cover = cover
        self.anchor = anchor
        self.skin = isSkin
        self.heads = heads
        shift = Self.places(cover: cover, hidden: hidden, skin: isSkin, heads: heads, width, height, before: before)
    }

    /// The same patch for masks that hide other cells of it: the pieces are laid out again.
    func hiding(_ hidden: [UInt8]) -> HairPatch {
        var patch = self
        if hidden.count == cover.count { patch.shift = Self.places(cover: cover, hidden: hidden, skin: skin, heads: heads, width, height, before: nil) }
        return patch
    }

    /// Where the picture for every cell of the hole comes from: how many cells across and down.
    ///
    /// Nothing is guessed and nothing is softened: a cell of the hole shows real picture from close by, moved as it
    /// is. (The hole was once filled the way textures are grown, cell by cell from whatever fitted best, with a soft
    /// guess under it and the pieces faded into each other. On a patterned wall that came out as a blur.)
    ///
    /// What shows of the hole round the masks is laid out in pieces, each moved as a whole, so a shelf stays a shelf:
    /// - A piece takes the picture from beside the hole, outwards on its own side of the head: what is behind a head
    ///   is most like what is beside it. Or from above the hole, when that is clearly nearer, as for a strip of hair
    ///   over the top of a mask. Never from below, where the shoulders are.
    /// - It moves just far enough for all of it to land on real picture that is not skin, and a little further.
    /// - A margin of what the mask hides goes with it, so a mask that has moved on a little shows the same piece and
    ///   never the hair under it.
    /// What the masks hide for sure only has to be real picture: each cell takes the nearest in its row.
    ///
    /// Video: a piece keeps the move it had the last time while that still lands on real picture. So the picture
    /// behind a head stays where it is when the head moves, as a wall does, and does not flicker.
    ///
    /// - hidden: how much of each cell the masks hide, 0...255; nil when no mask is known, and then all of the hole shows
    /// - skin: real picture that is not for copying
    /// - heads: the middle between the eyes and the size of every wearer's face, in cells
    static func places(cover: [UInt8], hidden: [UInt8]?, skin: [Bool], heads: [SIMD3<Float>], _ width: Int, _ height: Int, before: HairPatch?) -> [SIMD2<Float>] {
        let count = width * height
        var shift = [SIMD2<Float>](repeating: .zero, count: count)
        guard count > 0, cover.count == count, skin.count == count, let unit = heads.map(\.z).max() else { return shift }
        let hole = cover.map { $0 >= 128 }
        // Which side of its head a cell of the hole is on: to the left (-1) or the right (1) of the middle of the nearest.
        var side = [Int8](repeating: 1, count: count)
        for i in 0..<count where hole[i] {
            let (x, y) = (Float(i % width), Float(i / width))
            var (middle, least) = (heads[0].x, Float.infinity)
            for head in heads {
                let far = (x - head.x) * (x - head.x) + (y - head.y) * (y - head.y)
                if far < least { (middle, least) = (head.x, far) }
            }
            if x < middle { side[i] = -1 }
        }
        // How many cells of hole there are from a cell to the edge of the hole, itself counted: outwards along its row,
        // and up its column. Moved that far, the cell is the first real one.
        var out = [Int32](repeating: 0, count: count), up = out
        for y in 0..<height {
            var run: Int32 = 0
            for i in y * width..<(y + 1) * width {
                run = hole[i] ? run + 1 : 0
                if side[i] < 0 { out[i] = run }
            }
            run = 0
            for i in (y * width..<(y + 1) * width).reversed() {
                run = hole[i] ? run + 1 : 0
                if side[i] > 0 { out[i] = run }
            }
        }
        for i in 0..<count where hole[i] {
            up[i] = i >= width ? up[i - width] + 1 : 1
            shift[i] = SIMD2(Float(side[i]) * Float(out[i]), 0)
        }
        // What shows: the hole where no mask hides it, and a little way in from the masks' edges (a mask's own edge is
        // soft, and it is a few frames on by the time the patch is used).
        var deep = [Int32](repeating: 0, count: count)                   // how many cells it is to the nearest cell that no mask hides
        if let hidden, hidden.count == count {
            for i in 0..<count where hidden[i] >= 240 { deep[i] = Int32(width + height) }
            for i in 0..<count where deep[i] > 0 {
                let (x, y) = (i % width, i / width)
                if x > 0 { deep[i] = min(deep[i], deep[i - 1] + 1) }
                if y > 0 {
                    deep[i] = min(deep[i], deep[i - width] + 1)
                    if x > 0 { deep[i] = min(deep[i], deep[i - width - 1] + 1) }
                    if x < width - 1 { deep[i] = min(deep[i], deep[i - width + 1] + 1) }
                }
            }
            for i in (0..<count).reversed() where deep[i] > 0 {
                let (x, y) = (i % width, i / width)
                if x < width - 1 { deep[i] = min(deep[i], deep[i + 1] + 1) }
                if y < height - 1 {
                    deep[i] = min(deep[i], deep[i + width] + 1)
                    if x < width - 1 { deep[i] = min(deep[i], deep[i + width + 1] + 1) }
                    if x > 0 { deep[i] = min(deep[i], deep[i + width - 1] + 1) }
                }
            }
        }
        let inFrom = max(1, Int32((0.06 * unit).rounded()))
        // Which way out is nearer for a cell that shows: up (0), which is a little dearer, or sideways (-1, 1). 2: it does not show.
        var way = [Int8](repeating: 2, count: count)
        for i in 0..<count where hole[i] && deep[i] <= inFrom { way[i] = 13 * up[i] < 10 * out[i] ? 0 : side[i] }

        let margin = max(2, Int((0.08 * unit).rounded())), spare = max(2, Int32((0.06 * unit).rounded()))
        var taken = [Bool](repeating: false, count: count)               // the cells that have their move
        var seen = [Bool](repeating: false, count: count)                // the cells whose piece has been looked at
        for pass in [0, -1, 1] as [Int8] {
            for start in 0..<count where way[start] == pass && !seen[start] {
                seen[start] = true
                let region = [start] + spread(&seen, from: [start], steps: .max, 0..<width, 0..<height, width) { way[$0] == pass }
                var piece = region.filter { !taken[$0] }
                piece.forEach { taken[$0] = true }
                piece += spread(&taken, from: region, steps: margin, 0..<width, 0..<height, width) { hole[$0] && (pass == 0 || side[$0] == pass) }
                guard !piece.isEmpty else { continue }
                let reach = pass == 0 ? up : out
                let need = piece.reduce(Int32(1)) { max($0, reach[$1]) }
                func fits(_ move: Int32) -> Bool {
                    for i in piece {
                        let (x, y) = (i % width + Int(pass) * Int(move), i / width - (pass == 0 ? Int(move) : 0))
                        if y < 0 { return false }                         // above the picture there is nothing to take
                        guard x >= 0, x < width else { continue }         // (beside it, its edge goes on)
                        if hole[y * width + x] || skin[y * width + x] { return false }
                    }
                    return true
                }
                // (up: no further than the top of a head is from its side. What is nearer the top than the side is no
                // further from it; a cell under a chin, with the whole head above it, is.)
                let most = pass == 0 ? Int32(0.8 * unit) : Int32(width)
                var move: Int32?
                // Video: the move most of the piece had the last time, while it still does and is not far more than it takes.
                if let before, before.width == width, before.height == height {
                    var votes: [Int32: Int] = [:]
                    for i in piece where before.cover[i] >= 128 {
                        let was = before.shift[i]
                        if pass == 0 ? was.x == 0 && was.y < 0 : was.y == 0 && was.x * Float(pass) > 0 { votes[Int32(abs(was.x + was.y)), default: 0] += 1 }
                    }
                    if let old = votes.max(by: { $0.value < $1.value })?.key, old >= need, old <= 2 * (need + spare), old <= most, fits(old) { move = old }
                }
                if move == nil {
                    // far enough, and a little to spare: the edge of the hole is not where it was the next time
                    var far = need + spare
                    while far <= most, !fits(far) { far += 1 }
                    if far > most {
                        far = need
                        while far < need + spare, far <= most, !fits(far) { far += 1 }
                    }
                    if far <= most, fits(far) { move = far }
                }
                guard let move else {
                    guard pass == 0 else { continue }                     // (nowhere sideways: each cell keeps the nearest in its row)
                    // too far up, or under a chin: sideways after all
                    piece.forEach { taken[$0] = false }
                    for i in region {
                        way[i] = side[i]
                        seen[i] = false
                    }
                    continue
                }
                for i in piece { shift[i] = pass == 0 ? SIMD2(0, -Float(move)) : SIMD2(Float(pass) * Float(move), 0) }
            }
        }
        return shift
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
}
