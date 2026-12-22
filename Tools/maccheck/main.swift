// Runs the app's own face code on a Mac, where Vision works as on an iPhone, and compares its five points
// with where they really are on the test photos (KiguCamTests/Photos/points.json, from another engine).
//   swiftc -O -swift-version 5 -o maccheck Tools/maccheck/main.swift KiguCam/{Kigurumi,Mask,MaskFit,Light}.swift && ./maccheck out
import CoreImage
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
}
exit(wrong == 0 ? 0 : 1)
