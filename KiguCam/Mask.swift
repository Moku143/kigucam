import Foundation

/// A built-in mask: pictures of one kigurumi head from many angles.
/// Files live in the bundle under Masks/<id>/ and are made by Tools/maskmaker.
struct Mask: Decodable, Identifiable, Equatable {
    struct View: Decodable, Equatable {
        let file: String
        let yaw, pitch: Double
        let size: [Double]
        /// Where the wearer's own face is inside the mask, in picture pixels:
        /// left eye, right eye (as seen in the picture), nose base, mouth, chin.
        let points: [[Double]]
    }

    let id, name, color: String
    let order: Int
    /// The size this mask is made to be worn at (1 = as drawn). Masks that say nothing are worn at `Mask.usualSize`.
    var wornSize: Double? = nil
    /// The colour of the mask's skin, "#RRGGBB". The wearer's own neck is shown in it; masks that say nothing leave the neck as it is.
    var skin: String? = nil
    let views: [View]

    static func load(from folder: URL) throws -> [Mask] {
        try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
            .filter(\.hasDirectoryPath)
            .map { try JSONDecoder().decode(Mask.self, from: Data(contentsOf: $0.appendingPathComponent("mask.json"))) }
            .sorted { $0.order < $1.order }
    }
}
