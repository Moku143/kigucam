// Runs the app's own face code on a Mac, where Vision works as on an iPhone, and compares its five points
// with where they really are on the test photos (KiguCamTests/Photos/points.json, from another engine).
// Then it plays each photo as video, through the code the viewfinder uses, and checks that the wearer's own head,
// long hair and all, gets painted out with real picture: moved from elsewhere, not blurred.
//   swiftc -O -swift-version 5 -o maccheck Tools/maccheck/main.swift KiguCam/{Kigurumi,Mask,MaskFit,Light,Follow,Hair,HairModel}.swift && ./maccheck out
import CoreImage
import CoreVideo
import Foundation
import ImageIO

let photos = URL(fileURLWithPath: "KiguCamTests/Photos"), out = URL(fileURLWithPath: CommandLine.arguments[1])
let known = try JSONDecoder().decode([String: [[[Double]]]].self, from: Data(contentsOf: photos.appendingPathComponent("points.json")))
let names = ["left eye", "right eye", "nose", "mouth", "chin"]
var wrong = 0

func complain(_ text: String) { wrong += 1; print("::error::\(text)") }

/// An iPhone stores a portrait photo lying on its side with a note how to turn it, and a selfie mirrored as well.
func stored(_ photo: Data, _ note: CGImagePropertyOrientation) -> Data {
    let lying = CIImage(data: photo)!.oriented(note == .right ? .left : note)
        .settingProperties([kCGImagePropertyOrientation as String: Int(note.rawValue)])
    return CIContext().jpegRepresentation(of: lying, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)!
}

func shape(_ photo: Data) -> [Int] {
    let info = CGImageSourceCopyPropertiesAtIndex(CGImageSourceCreateWithData(photo as CFData, nil)!, 0, nil)! as! [String: Any]
    return [kCGImagePropertyPixelWidth, kCGImagePropertyPixelHeight, kCGImagePropertyOrientation].map { info[$0 as String] as? Int ?? 1 }
}

for (name, people) in known.sorted(by: { $0.key < $1.key }) {
    let upright = try Data(contentsOf: photos.appendingPathComponent("\(name).jpg"))
    for (photo, data) in [(name, upright), ("\(name)-back-camera", stored(upright, .right)), ("\(name)-selfie", stored(upright, .leftMirrored))] {
        guard let kigurumi = try Kigurumi(photoData: data) else { fatalError(photo) }
        if kigurumi.faces.count != people.count { complain("\(photo): \(kigurumi.faces.count) faces, expected \(people.count)") }
        for person in people {
            func off(_ face: FacePoints) -> [Double] { zip(face.all, person).map { hypot($0.x - $1[0], $0.y - $1[1]) / face.size } }
            guard let face = kigurumi.faces.map(\.points).min(by: { off($0).max()! < off($1).max()! }) else { continue }
            let angles = [face.yaw, face.pitch].map { $0.map { String(format: "%.0f", $0) } ?? "?" }
            print(photo, "file \(shape(data)) yaw \(angles[0]) pitch \(angles[1])", zip(names, off(face)).map { "\($0) \(Int(($1 * 100).rounded()))%" }.joined(separator: ", "))
            if off(face).max()! > 0.15 { complain("\(photo): a point is more than 15% of the face away from where it is") }
        }
        for mask in Mask.all where photo == name || mask == Mask.all[0] {
            guard let worn = kigurumi.wearing(mask) else { complain("\(photo): no picture"); continue }
            if shape(worn) != shape(upright) { complain("\(photo): the result is \(shape(worn)), expected \(shape(upright))") }
            try worn.write(to: out.appendingPathComponent("mac-\(photo)-\(mask.id).jpg"))
        }
    }

    // Video: ten frames 1080 wide, the picture drifting 4 pixels to the right in each.
    guard let picture = CIImage(data: upright) else { fatalError(name) }
    let fit = 1080 / picture.extent.width
    var follower = Follower(), last = picture, spent = 0.0
    let watch = HairWatch()
    for step in 0..<10 {
        var made: CVPixelBuffer?
        guard CVPixelBufferCreate(nil, 1080, Int(picture.extent.height * fit), kCVPixelFormatType_32BGRA,
                                  [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary, &made) == kCVReturnSuccess, let frame = made else { fatalError("no frame") }
        // (the picture's own edge repeated where it has drifted away, or hair would be painted with the blackness there)
        Kigurumi.context.render(picture.clampedToExtent().transformed(by: CGAffineTransform(scaleX: fit, y: fit).concatenating(CGAffineTransform(translationX: CGFloat(4 * step), y: 0))), to: frame)
        let start = Date()
        last = Kigurumi.live(frame, &follower, watch, in: Mask.all[0], size: Mask.all[0].ownSize)
        _ = Kigurumi.context.createCGImage(last, from: last.extent)
        if step > 0 { spent += Date().timeIntervalSince(start) }
    }
    if follower.wearers.count != people.count { complain("\(name) as video: \(follower.wearers.count) faces, expected \(people.count)") }
    for person in people {
        let there = person.map { CGPoint(x: $0[0] * fit + 36, y: $0[1] * fit) }
        func off(_ wearer: Wearer) -> Double { zip(wearer.points.all, there).map { hypot($0.x - $1.x, $0.y - $1.y) / wearer.points.size }.max()! }
        guard let wearer = follower.wearers.min(by: { off($0) < off($1) }) else { continue }
        print("\(name) as video: furthest point \(Int((off(wearer) * 100).rounded()))%, angle \(wearer.view.map { Mask.all[0].views[$0].file } ?? "none"), \(wearer.isWorn ? "worn" : "not worn"), \(Int(spent / 9 * 1000)) ms a frame on this Mac")
        if off(wearer) > 0.15 || !wearer.isWorn || wearer.view == nil { complain("\(name) as video: the mask is not on the face") }
    }
    try Kigurumi.context.jpegRepresentation(of: last, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)?.write(to: out.appendingPathComponent("mac-live-\(name).jpg"))
}
// Hair. The Core ML copy of the hair model must say what the original says (Tools/hairmodel wrote that down for
// long.jpg), and the long hair in the photo must be gone before the mask goes on.
func cells(_ picture: CIImage, side: Int = 128) -> [UInt8] {
    var rgba = [UInt8](repeating: 0, count: side * side * 4)
    let area = CGRect(x: 0, y: 0, width: side, height: side)
    let fit = CGAffineTransform(scaleX: CGFloat(side) / picture.extent.width, y: CGFloat(side) / picture.extent.height)
    guard let image = Kigurumi.context.createCGImage(picture.transformed(by: fit), from: area) else { return rgba }
    rgba.withUnsafeMutableBytes {
        CGContext(data: $0.baseAddress, width: side, height: side, bitsPerComponent: 8, bytesPerRow: side * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)?.draw(image, in: area)
    }
    return rgba
}
let long = try Data(contentsOf: photos.appendingPathComponent("long.jpg"))
let said = [UInt8](try Data(contentsOf: photos.appendingPathComponent("long-hair.bin")))
var clock = Date()
if let chance = HairModel.chance(of: CIImage(data: long)!, width: 128, height: 128) {
    let first = Int(Date().timeIntervalSince(clock) * 1000)
    clock = Date()
    _ = HairModel.chance(of: CIImage(data: long)!, width: 128, height: 128)
    var (both, either, gap) = (0, 0, 0)
    for (now, then) in zip(chance, said) {
        both += now > 127 && then > 127 ? 1 : 0
        either += now > 127 || then > 127 ? 1 : 0
        gap += abs(Int(now) - Int(then))
    }
    print("hair model: \(both * 100 / max(either, 1))% the same area as the original, \(gap * 100 / said.count / 255)% mean gap, first answer \(first) ms, the next \(Int(Date().timeIntervalSince(clock) * 1000)) ms on this Mac")
    if both * 100 < either * 90 { complain("hair: the Core ML model does not say what the original says") }
} else {
    complain("hair: the model did not run")
}
// The model that knows clothes and skin, held to what the original says about the same photo (Tools/peoplemodel).
let parted = [UInt8](try Data(contentsOf: photos.appendingPathComponent("long-people.bin")))
clock = Date()
if let parts = PeopleModel.parts(of: CIImage(data: long)!, width: 64, height: 64) {
    let first = Int(Date().timeIntervalSince(clock) * 1000)
    clock = Date()
    _ = PeopleModel.parts(of: CIImage(data: long)!, width: 64, height: 64)
    for (name, now, then) in [("clothes", parts.clothes, Array(parted[..<4096])), ("skin", parts.skin, Array(parted[4096...]))] {
        let both = zip(now, then).filter { $0 > 127 && $1 > 127 }.count, either = zip(now, then).filter { $0 > 127 || $1 > 127 }.count
        print("people model, \(name): \(both * 100 / max(either, 1))% the same area as the original (\(both) cells)")
        if both * 100 < either * 90 || both < 300 { complain("\(name): the Core ML model does not say what the original says") }
    }
    print("people model: first answer \(first) ms, the next \(Int(Date().timeIntervalSince(clock) * 1000)) ms on this Mac")
} else {
    complain("people: the model did not run")
}
// The second look, at the head from near, must add to the first and not see hair elsewhere. (The hair in this photo is black.)
if let picture = CIImage(data: long), let person = known["long"]?.first {
    let (w, h) = (96, Int((96 * picture.extent.height / picture.extent.width).rounded()))
    let at = person.map { CGPoint(x: $0[0] * 96 / Double(picture.extent.width), y: $0[1] * 96 / Double(picture.extent.width)) }
    if let far = HairModel.chance(of: picture, width: w, height: h),
       let both = HairModel.chance(of: picture, width: w, height: h, near: [FacePoints(leftEye: at[0], rightEye: at[1], nose: at[2], mouth: at[3], chin: at[4])]) {
        let photo = cells(picture)
        var (first, second, added, dark) = (0, 0, 0, 0)
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x, j = (y * 128 / h * 128 + x * 128 / w) * 4
                first += far[i] > 127 ? 1 : 0
                second += both[i] > 127 ? 1 : 0
                guard both[i] > 127, far[i] <= 127 else { continue }
                added += 1
                dark += Int(photo[j]) + Int(photo[j + 1]) + Int(photo[j + 2]) < 180 ? 1 : 0
            }
        }
        print("hair model, second look from near: \(first) cells of hair after the first look, \(second) after both; \(dark) of the \(added) added ones are dark in the photo")
        // (twice as much hair as the first look found can only be hair in the wrong place; the rest is for reading)
        if second > 2 * first { complain("hair: the second look sees hair where there is none") }
    } else {
        complain("hair: no second look")
    }
}
// The head is painted out with real picture from elsewhere, moved there by a small Core Image kernel (Tools/remap).
print("moving the picture:", Kigurumi.remap.map { $0.isMetal ? "the Metal kernel" : "the kernel in the old language (the Metal one did not load)" } ?? "no kernel")
if Kigurumi.remap == nil { complain("hair: no kernel to move the picture with, so no head will be painted out") }
// Does it move it the right way? On a picture made for it: four quarters, red and green above blue and white, under
// 32 x 32 cells of 8 points.
do {
    let side = 256.0, fit = CGAffineTransform(scaleX: 8, y: 8), whole = CGRect(x: 0, y: 0, width: side, height: side)
    func quarter(_ x: Double, _ y: Double, _ colour: CIColor) -> CIImage { CIImage(color: colour).cropped(to: CGRect(x: x, y: y, width: side / 2, height: side / 2)) }
    // (Core Image counts upwards: the top row is the one at y = 128)
    func colour(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat) -> CIColor { CIColor(red: r, green: g, blue: b) }
    let quarters = quarter(0, 128, colour(1, 0, 0)).composited(over: quarter(128, 128, colour(0, 1, 0))).composited(over: quarter(0, 0, colour(0, 0, 1))).composited(over: quarter(128, 0, colour(1, 1, 1)))
    /// The corners: top left, top right, bottom left, bottom right.
    func seen(_ picture: CIImage?) -> [[Int]] {
        guard let picture else { return [] }
        let small = cells(picture.cropped(to: whole), side: 4)
        return [0, 3, 12, 15].map { i in (0..<3).map { Int(small[i * 4 + $0]) } }
    }
    func near(_ a: [[Int]], _ b: [[Int]]) -> Bool { a.count == b.count && zip(a, b).allSatisfy { zip($0, $1).allSatisfy { abs($0 - $1) < 12 } } }
    let (red, green, blue, white) = ([255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255])
    if !near(seen(quarters), [red, green, blue, white]) { complain("the picture for testing is not what it should be: \(seen(quarters))") }
    // every cell takes its picture from 16 cells to the right: the right half shows on the left as well
    let across = Kigurumi.copied(quarters, from: [SIMD2<Float>](repeating: SIMD2(16, 0), count: 32 * 32), 32, fit, scale: 0.125)
    if !near(seen(across), [green, green, white, white]) { complain("moving the picture: from the right gives \(seen(across))") }
    // and from 16 cells further down: the lower half shows on top as well
    let down = Kigurumi.copied(quarters, from: [SIMD2<Float>](repeating: SIMD2(0, 16), count: 32 * 32), 32, fit, scale: 0.125)
    if !near(seen(down), [blue, white, blue, white]) { complain("moving the picture: from below gives \(seen(down))") }
    print("moving the picture for testing: from the right \(seen(across).first ?? []), from below \(seen(down).first ?? [])")
}
/// How much each cell differs from the next one to the right and below, on average over the cells asked for.
func detail(_ rgba: [UInt8], side: Int, where isIn: (Int, Int) -> Bool) -> Double {
    func light(_ x: Int, _ y: Int) -> Int { (0..<3).reduce(0) { $0 + Int(rgba[(y * side + x) * 4 + $1]) } }
    var (sum, cells) = (0, 0)
    for y in 0..<side - 1 {
        for x in 0..<side - 1 where isIn(x, y) {
            sum += abs(light(x + 1, y) - light(x, y)) + abs(light(x, y + 1) - light(x, y))
            cells += 1
        }
    }
    return Double(sum) / Double(max(cells, 1))
}
for name in ["long", "long-turned"] {
    guard let kigurumi = try Kigurumi(photoData: Data(contentsOf: photos.appendingPathComponent("\(name).jpg"))) else { fatalError(name) }
    guard kigurumi.hair != nil else { complain("\(name): nothing painted out"); continue }
    try kigurumi.hairMarked()?.write(to: out.appendingPathComponent("mac-\(name)-hair.jpg"))
    try Kigurumi.context.jpegRepresentation(of: kigurumi.bare, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)?.write(to: out.appendingPathComponent("mac-\(name)-bare.jpg"))
    // What the models handed to the patch on this Mac, asked again the way the app asks (the same small copy, the
    // same faces), for reading off the Mac: they differ a little from the originals, and a rule can turn on that.
    do {
        let scale = 512 / max(kigurumi.photo.extent.width, kigurumi.photo.extent.height), small = kigurumi.photo.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let (w, h) = (max(1, Int(small.extent.width)), max(1, Int(small.extent.height)))
        func cell(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x * scale, y: p.y * scale) }
        let heads = kigurumi.faces.filter { Wearer($0.points, $0.light).isWorn }.map {
            FacePoints(leftEye: cell($0.points.leftEye), rightEye: cell($0.points.rightEye), nose: cell($0.points.nose), mouth: cell($0.points.mouth), chin: cell($0.points.chin))
        }
        let parts = PeopleModel.parts(of: kigurumi.photo, width: w, height: h, near: heads)
        for (map, cells) in [("chance", HairModel.chance(of: kigurumi.photo, width: w, height: h, near: heads)), ("clothes", parts?.clothes), ("skin", parts?.skin),
                             ("person", PersonModel.chance(of: kigurumi.photo, width: w, height: h, quick: false))] {
            if let cells { try Data(cells).write(to: out.appendingPathComponent("mac-\(name)-\(map)-\(w)x\(h).bin")) }
        }
        print("\(name): faces in cells of the small copy (\(w) x \(h)):", heads.map { [$0.leftEye, $0.rightEye, $0.nose, $0.mouth, $0.chin].map { "\(Int(($0.x * 10).rounded()))/\(Int(($0.y * 10).rounded()))" }.joined(separator: " ") })
        // What a mask hides, as the patch is told when that mask goes on (rows from the top, like the patch's cells):
        // it must lie on the face, forehead and all, and nowhere on the edge of the photo, where no mask reaches in
        // these two (hair that touches the edge of a mask's own picture once ran on to there). Kept for reading off the Mac.
        for mask in Mask.all where mask.wornSize != nil || mask == Mask.all[0] {
            guard let hidden = Kigurumi.hidden(by: mask, on: kigurumi.faces.map { Wearer($0.points, $0.light) }, size: mask.ownSize, in: kigurumi.photo, side: 512), hidden.count == w * h else {
                complain("\(name): nothing said about what \(mask.id) hides")
                continue
            }
            try Data(hidden).write(to: out.appendingPathComponent("mac-\(name)-hidden-\(mask.id)-\(w)x\(h).bin"))
            func isHidden(_ x: Double, _ y: Double) -> Bool { (0..<w).contains(Int(x)) && (0..<h).contains(Int(y)) && hidden[Int(y) * w + Int(x)] >= 240 }
            let onFaces = heads.allSatisfy { face in
                let (x, y) = (Double(face.leftEye.x + face.rightEye.x) / 2, Double(face.leftEye.y + face.rightEye.y) / 2)
                return isHidden(x, y) && isHidden(x, y - 0.5 * Double(face.size))
            }
            let onEdge = (0..<w).filter { hidden[$0] >= 128 || hidden[(h - 1) * w + $0] >= 128 }.count + (0..<h).filter { hidden[$0 * w] >= 128 || hidden[$0 * w + w - 1] >= 128 }.count
            print("\(name): \(mask.id) at its own size hides \(hidden.filter { $0 >= 240 }.count * 100 / hidden.count)% of the picture, \(onFaces ? "the faces among it" : "but not the faces"), \(onEdge) cells of it on the photo's edge")
            if !onFaces || onEdge > 0 { complain("\(name): what \(mask.id) hides is not where the mask is") }
        }
    }
    guard name == "long" else { continue }
    // the hair is black: count the dark cells where the original model is sure of hair, before and after
    func dark(_ rgba: [UInt8]) -> Int { said.indices.filter { said[$0] > 200 && Int(rgba[$0 * 4]) + Int(rgba[$0 * 4 + 1]) + Int(rgba[$0 * 4 + 2]) < 180 }.count }
    let (before, after) = (dark(cells(kigurumi.photo)), dark(cells(kigurumi.bare)))
    print("\(name): dark cells where the hair is: \(before) before, \(after) after painting it out")
    // (one in fourteen may stay: where the people model calls this drawn hair clothes, a few cells are left for the sake of real collars)
    if before < 500 || after * 14 > before { complain("\(name): the hair is still there") }
    // and what is there instead must be as sharp as the background beside it (the top corners), not a blur
    let fine = cells(kigurumi.bare, side: 256)
    let there = detail(fine, side: 256) { x, y in y < 128 && said[y / 2 * 128 + x / 2] > 200 }
    let beside = detail(fine, side: 256) { x, y in y < 42 && (x < 64 || x >= 192) }
    print("\(name): detail where the hair was \(String(format: "%.1f", there)), in the background beside it \(String(format: "%.1f", beside))")
    if there < 0.7 * beside || there > 2.5 * beside { complain("\(name): what is painted over the hair is blurred, or hair is left") }
}
// the smallest size the slider offers, to look at
try Kigurumi(photoData: Data(contentsOf: photos.appendingPathComponent("woman.jpg")))?.wearing(Mask.all[0], size: 0.6)?.write(to: out.appendingPathComponent("mac-woman-\(Mask.all[0].id)-size60.jpg"))
exit(wrong == 0 ? 0 : 1)
