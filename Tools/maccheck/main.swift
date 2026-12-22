// Runs the app's own face code on a Mac, where Vision works as on an iPhone, and compares its five points
// with where they really are on the test photos (KiguCamTests/Photos/points.json, from another engine).
//   swiftc -O -swift-version 5 -o maccheck Tools/maccheck/main.swift KiguCam/{Kigurumi,Mask,MaskFit,Light}.swift && ./maccheck out
import Foundation

let photos = URL(fileURLWithPath: "KiguCamTests/Photos"), out = URL(fileURLWithPath: CommandLine.arguments[1])
let known = try JSONDecoder().decode([String: [[[Double]]]].self, from: Data(contentsOf: photos.appendingPathComponent("points.json")))
let names = ["left eye", "right eye", "nose", "mouth", "chin"]
var wrong = 0

for (photo, people) in known.sorted(by: { $0.key < $1.key }) {
    guard let kigurumi = try Kigurumi(photoData: Data(contentsOf: photos.appendingPathComponent("\(photo).jpg"))) else { fatalError(photo) }
    if kigurumi.faces.count != people.count { wrong += 1; print("::error::\(photo): \(kigurumi.faces.count) faces, expected \(people.count)") }
    for person in people {
        func off(_ face: FacePoints) -> [Double] { zip(face.all, person).map { hypot($0.x - $1[0], $0.y - $1[1]) / face.size } }
        guard let face = kigurumi.faces.map(\.points).min(by: { off($0).max()! < off($1).max()! }) else { continue }
        let angles = [face.yaw, face.pitch].map { $0.map { String(format: "%.0f", $0) } ?? "?" }
        print(photo, "yaw \(angles[0]) pitch \(angles[1])", zip(names, off(face)).map { "\($0) \(Int(($1 * 100).rounded()))%" }.joined(separator: ", "))
        if off(face).max()! > 0.15 { wrong += 1; print("::error::\(photo): a point is more than 15% of the face away from where it is") }
    }
    for mask in Mask.all { try kigurumi.wearing(mask)?.write(to: out.appendingPathComponent("mac-\(photo)-\(mask.id).jpg")) }
}
exit(wrong == 0 ? 0 : 1)
