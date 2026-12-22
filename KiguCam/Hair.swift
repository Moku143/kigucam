import Foundation

/// The wearers' own hair in a photo, and what to paint over it, so long hair does not hang out from under the mask.
/// Works on a small copy of the photo, cell by cell, top row first.
struct HairPatch: Equatable {
    let width: Int, height: Int
    /// How much of each cell is painted over, 0...255: all of it on the hair, fading out around it.
    let cover: [UInt8]
    /// What is painted there. First choice: what lies beside the hair, mirrored into its place. Real background and
    /// clothes keep their sharpness and grain, which no guess has. For every cell, how many cells to the side its picture
    /// comes from (negative: from the left), and how far that can be trusted, 0...255.
    let shift: [Float]
    let sharp: [UInt8]
    /// Where that cannot be trusted, a soft guess, 4 bytes a cell like the photo: the colours around, carried inwards.
    let paint: [UInt8]

    /// - rgba: the small copy of the photo, sRGB, 4 bytes a cell
    /// - chance: how sure the hair model is of each cell, 0...255
    /// - faces: the faces that will wear a mask, in cells of the copy
    /// - before: in video, the patch of the frame before
    ///
    /// Nil when there is no hair to hide.
    init?(rgba: [UInt8], chance: [UInt8], width: Int, height: Int, faces: [FacePoints], before: HairPatch? = nil) {
        let count = width * height
        guard count > 0, rgba.count == count * 4, chance.count == count else { return nil }

        // brightness and two colour axes (Y'CbCr): cheap, and close enough to how different two colours look
        func colour(_ i: Int) -> SIMD3<Float> {
            let (r, g, b) = (Float(rgba[i * 4]), Float(rgba[i * 4 + 1]), Float(rgba[i * 4 + 2]))
            let y = 0.299 * r + 0.587 * g + 0.114 * b
            return SIMD3(y, 0.564 * (b - y), 0.713 * (r - y))
        }

        var solid = [Bool](repeating: false, count: count)       // hair of any wearer, with a margin
        var isHair = solid                                        // and without
        var isSkin = [Bool](repeating: false, count: count)
        var largest = 0.0
        for face in faces {
            let s = face.size
            guard s.isFinite, s >= 4, s < Double(width + height) else { continue }
            let (cx, cy) = (Double(face.leftEye.x + face.rightEye.x) / 2, Double(face.leftEye.y + face.rightEye.y) / 2)
            // only around this head: other people keep their hair
            let (x0, x1) = (max(0, Int(cx - 2.4 * s)), min(width, Int(cx + 2.4 * s) + 1))
            let (y0, y1) = (max(0, Int(cy - 2.2 * s)), min(height, Int(Double(face.chin.y) + 3.2 * s) + 1))
            guard x0 < x1, y0 < y1 else { continue }
            let (xs, ys) = (x0..<x1, y0..<y1)

            // Sure hair, and from there through everything the model half believes in.
            var mine = [Bool](repeating: false, count: count)
            var sure: [Int] = []
            for y in ys { for x in xs where chance[y * width + x] >= 153 { sure.append(y * width + x) } }
            guard sure.count >= max(4, Int(0.05 * s * s)) else { continue }
            sure.forEach { mine[$0] = true }
            var hair = sure + Self.spread(&mine, from: sure, steps: .max, xs, ys, width) { chance[$0] >= 20 }

            // The model loses long strands towards their ends. They have the colour of the hair it is sure of,
            // so from the hair found, a short way on through cells of that colour that are not skin.
            let like = Likeness(sure.map(colour))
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
            func isInFace(_ i: Int) -> Bool {
                let (dx, dy) = ((Double(i % width) - cx) / (0.7 * s), (Double(i / width) - cy - 0.2 * s) / (0.9 * s))
                return dx * dx + dy * dy < 1
            }
            let more = Self.spread(&mine, from: hair, steps: max(2, Int((0.2 * s).rounded())), xs, ys, width) {
                // not where the model is sure there is no hair, and not into the face (dark eyes and brows are not hair)
                guard chance[$0] >= 3, !isInFace($0) else { return false }
                let c = colour($0), gap = like.gap(c)
                return gap < 10 && gap < skinGap(c)
            }
            // Hair and clothes of one colour: rather leave strands than take the clothes along.
            if more.count > hair.count * 8 / 10 { more.forEach { mine[$0] = false } } else { hair += more }

            // The face and the neck are the last things to paint hair with. By where they are, not by their colour:
            // a wall or a jumper can have the colour of skin.
            let neck = (Double(face.chin.x) + cx) / 2
            func isFaceOrNeck(_ i: Int) -> Bool {
                let (dx, dy) = ((Double(i % width) - neck) / (0.65 * s), Double(i / width) - Double(face.chin.y))
                return isInFace(i) || (abs(dx) < 1 && dy > -0.5 * s && dy < 0.9 * s)
            }
            // A margin round the hair, for the strands at its edge. Not over the skin of the face and neck: there the
            // hair ends at a clear line, and a margin would cut a jagged strip off the neck.
            hair.forEach { isHair[$0] = true }
            hair += Self.spread(&mine, from: hair, steps: max(2, Int((0.07 * s).rounded())), 0..<width, 0..<height, width) {
                !(isFaceOrNeck($0) && skinGap(colour($0)) < 2.5)
            }
            hair.forEach { solid[$0] = true }
            largest = max(largest, s)
            for y in ys { for i in y * width + x0..<y * width + x1 where isFaceOrNeck(i) { isSkin[i] = true } }
        }
        guard largest > 0 else { return nil }

        let soft = Self.blurred(solid.map { $0 ? Float(1) : 0 }, width, height, reach: max(1, Int((0.025 * largest).rounded())))
        // (the soft edge must not thin the cover on the hair itself, where the margin was held back)
        var cover = soft.indices.map { isHair[$0] ? 255 : UInt8(max(0, min(255, soft[$0] * 255 + 0.5))) }
        // Video: the model draws the edge of the hair a little differently in every frame. What was covered a moment
        // ago stays covered for a few frames more: too much cover only mirrors some more background, too little flickers.
        let before = before.flatMap { $0.width == width && $0.height == height ? $0 : nil }
        if let before {
            for i in 0..<count where before.cover[i] >= 147 { cover[i] = max(cover[i], UInt8(Int(before.cover[i]) * 7 / 8)) }
        }
        // what may be copied: everything not painted over, skin only as a last resort
        let weight: [Float] = (0..<count).map { cover[$0] > 0 ? 0 : isSkin[$0] ? 0.04 : 1 }
        // The gap to fill ends halfway down the fading edge of the cover: beyond that the picture is itself again.
        let gap = cover.map { $0 >= 128 }
        var (shift, trust) = Self.mirrored(gap, good: (0..<count).map { !gap[$0] && !isSkin[$0] }, width, height, reach: max(2, Int((0.08 * largest).rounded())))
        if let before {
            // the edge of the cover trembles a little from frame to frame, and the mirrored picture would tremble twice as much
            for i in 0..<count where trust[i] > 0 && before.sharp[i] > 0 && cover[i] > 0 && before.cover[i] > 0 && abs(shift[i] - before.shift[i]) <= 6 {
                shift[i] = (shift[i] + before.shift[i]) / 2
            }
        }
        self.width = width
        self.height = height
        self.cover = cover
        self.shift = shift
        sharp = trust.map { UInt8(max(0, min(255, $0 * 255 + 0.5))) }
        paint = Self.filled(rgba, width, height, weight: weight)
    }

    /// How far a colour is from a set of colours, counted in how widely the set itself is spread (0 = its middle).
    private struct Likeness {
        var middle = SIMD3<Float>(repeating: 0)
        var turn = (SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, 0, 1))      // the inverse of the spread, row by row

        init(_ colours: [SIMD3<Float>]) {
            let n = Float(max(colours.count, 1))
            middle = colours.reduce(SIMD3<Float>(repeating: 0), +) / n
            // a little slack, or hair of one flat colour would accept nothing but itself
            var s: [[Double]] = [[64, 0, 0], [0, 16, 0], [0, 0, 16]]
            for c in colours {
                let v = c - middle
                for j in 0..<3 { for k in 0..<3 { s[j][k] += Double(v[j] * v[k] / n) } }
            }
            func minor(_ a: Int, _ b: Int, _ c: Int, _ e: Int) -> Double { s[a][c] * s[b][e] - s[a][e] * s[b][c] }
            let d = s[0][0] * minor(1, 2, 1, 2) - s[0][1] * minor(1, 2, 0, 2) + s[0][2] * minor(1, 2, 0, 1)
            guard d > 1e-9 else { return }
            func row(_ j: Int) -> SIMD3<Float> {
                SIMD3(Float(minor(1, 2, (j + 1) % 3, (j + 2) % 3) / d), Float(minor(2, 0, (j + 1) % 3, (j + 2) % 3) / d), Float(minor(0, 1, (j + 1) % 3, (j + 2) % 3) / d))
            }
            turn = (row(0), row(1), row(2))
        }

        func gap(_ c: SIMD3<Float>) -> Float {
            let v = c - middle
            return (v * SIMD3((turn.0 * v).sum(), (turn.1 * v).sum(), (turn.2 * v).sum())).sum()
        }
    }

    /// Takes the cells next to `front` that `may` be taken, then the ones next to those, at most `steps` times
    /// and only inside xs and ys. Returns the cells it took.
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

    /// For every cell of the gap, where beside it (in the same row) its picture can be copied from, mirrored at the
    /// edge of the gap, and how far that can be trusted (0...1). The other cells stay as they are: no shift, full trust.
    /// Only `good` cells are copied: real picture, and not the face or the neck.
    ///
    /// Beside, never above or below: below hair are shoulders, and a mirrored shoulder is worse than any guess.
    private static func mirrored(_ gap: [Bool], good: [Bool], _ width: Int, _ height: Int, reach: Int) -> (shift: [Float], trust: [Float]) {
        let count = width * height
        // The edges of the gap a cell is in, and how many good cells lie beyond each.
        var left = [Float](repeating: .infinity, count: count), right = [Float](repeating: -.infinity, count: count)
        var roomLeft = [Float](repeating: 0, count: count), roomRight = roomLeft
        for row in stride(from: 0, to: count, by: width) {
            var a = 0
            while a < width {
                guard gap[row + a] else { a += 1; continue }
                var b = a                                                   // this stretch of the gap is a..<b
                while b < width, gap[row + b] { b += 1 }
                var (l, r) = (0, 0)
                while a - 1 - l >= 0, good[row + a - 1 - l] { l += 1 }
                while b + r < width, good[row + b + r] { r += 1 }
                for i in a..<b {
                    if l >= 2 { (left[row + i], roomLeft[row + i]) = (Float(a), Float(l)) }
                    if r >= 2 { (right[row + i], roomRight[row + i]) = (Float(b - 1), Float(r)) }
                }
                a = b
            }
        }
        // Mirrored row by row at its own edge, a slanting or ragged edge would tear the picture into stripes. So every
        // cell takes the outermost edge of the rows around it, and that is smoothed: the mirror becomes one even line.
        func even(_ edge: [Float], none: Float, outermost: (Float, Float) -> Float) -> [Float] {
            var wide = edge
            for i in 0..<count where edge[i].isFinite {
                var (best, up, down) = (edge[i], i - width, i + width)
                for _ in 0..<reach {
                    if up >= 0, edge[up].isFinite { best = outermost(best, edge[up]) }
                    if down < count, edge[down].isFinite { best = outermost(best, edge[down]) }
                    up -= width
                    down += width
                }
                wide[i] = best
            }
            var smooth = wide
            for by in [width, 1] {                                           // up and down, then along the row
                let from = smooth
                for i in 0..<count where from[i].isFinite {
                    var (sum, n) = (from[i], Float(1))
                    for side in stride(from: -by, through: by, by: 2 * by) {
                        var j = i + side
                        for _ in 0..<reach {
                            guard j >= 0, j < count, from[j].isFinite, by == width || j / width == i / width else { break }
                            sum += from[j]
                            n += 1
                            j += side
                        }
                    }
                    smooth[i] = sum / n
                }
            }
            // a side that only one row can copy from would show as a stripe
            for i in 0..<count where edge[i].isFinite {
                let (up, down) = (i - width, i + width)
                if (up >= 0 && gap[up] && !edge[up].isFinite) || (down < count && gap[down] && !edge[down].isFinite) { smooth[i] = none }
            }
            return smooth
        }
        let (lineLeft, lineRight) = (even(left, none: .infinity, outermost: min), even(right, none: -.infinity, outermost: max))

        var shift = [Float](repeating: 0, count: count)
        var trust = gap.map { $0 ? Float(0) : 1 }
        for i in 0..<count where gap[i] {
            let x = Float(i % width), row = i - i % width
            // How far to the side the picture for this cell lies: as far beyond the line as the cell is inside it,
            // and there and back again when the gap is wider than what lies beside it. And how good that is: a narrow
            // strip copied back and forth looks striped.
            func from(_ line: Float, _ edge: Float, _ room: Float, _ side: Float) -> (move: Float, trust: Float)? {
                let free = room - abs(edge - line) - 1                      // good cells beyond the line, less the first
                guard line.isFinite, free >= 3 else { return nil }
                let depth = abs(x - line)
                var back = depth.truncatingRemainder(dividingBy: 2 * free)
                if back > free { back = 2 * free - back }
                let move = side * (depth + 1 + back), low = Int((x + move).rounded(.down)), high = Int((x + move).rounded(.up))
                // which side is not decided by what happens to lie there: one odd cell would draw a line down the picture
                let isThere = low >= 0 && high < width && good[row + low] && good[row + high]
                return (move, isThere ? min(1, free / 6) * max(0, min(1, 1.5 - 0.5 * depth / free)) : 0)
            }
            let l = from(lineLeft[i], left[i], roomLeft[i], -1), r = from(lineRight[i], right[i], roomRight[i], 1)
            var best = l ?? r
            if let l, let r {
                best = abs(l.move) <= abs(r.move) ? l : r                    // the nearer side
                // where a gap is filled from both sides, the two meet in a seam: no trust there
                let apart: Float = abs(abs(l.move) - abs(r.move))
                best?.trust *= min(1, apart / 8)
            }
            guard let best else { continue }
            shift[i] = best.move
            trust[i] = best.trust
        }
        // and trust ends gently, not at a line (the doubt is what gets spread, so that the picture's own edge is no doubt)
        let doubt = blurred(trust.map { 1 - $0 }, width, height, reach: 2)
        trust = trust.indices.map { min(trust[$0], 1 - doubt[$0]) }
        // Between cells, shifts are read as something in between. At the far edge of a gap, a long shift beside none
        // at all would give a strip of nonsense: so the cells just outside take the shift of the gap beside them.
        // They show almost nothing of it, the cover is thin there.
        var isSet = gap
        for by in [1, width] {                                              // along the row first, then up and down
            for _ in 0..<2 {
                let (was, from) = (isSet, shift)
                for i in 0..<count where !was[i] {
                    for j in [i - by, i + by] where j >= 0 && j < count && was[j] && (by == width || j / width == i / width) {
                        (shift[i], trust[i], isSet[i]) = (from[j], trust[j], true)
                    }
                }
            }
        }
        return (shift, trust)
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
