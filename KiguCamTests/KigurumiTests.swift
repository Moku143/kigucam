import UIKit
import XCTest
@testable import KiguCam

/// The people in Photos are computer-made (MakeHuman, CC0): nobody real is in them.
final class KigurumiTests: XCTestCase {
    private func photo(_ name: String) throws -> Data {
        try Data(contentsOf: XCTUnwrap(Bundle(for: Self.self).url(forResource: name, withExtension: "jpg")))
    }

    func testEveryMaskIsComplete() throws {
        XCTAssertEqual(Mask.all.map(\.id), ["hana", "duri", "bori", "seola", "yuja", "noeul"])
        for mask in Mask.all {
            XCTAssertNotNil(mask.thumbnail, mask.id)
            XCTAssertEqual(mask.views.count, 55, mask.id)
            for view in mask.views {
                let picture = try XCTUnwrap(CIImage(contentsOf: mask.url(of: view)), view.file)
                XCTAssertEqual([picture.extent.width, picture.extent.height], view.size.map { CGFloat($0) }, view.file)
            }
        }
    }

    func testMasksGoOnEveryFace() throws {
        for (name, people) in [("woman", 1), ("man", 1), ("pair", 2)] {
            let kigurumi = try XCTUnwrap(Kigurumi(photoData: photo(name)))
            XCTAssertEqual(kigurumi.faces.count, people, name)
            for mask in Mask.all {
                let worn = try XCTUnwrap(kigurumi.wearing(mask).flatMap(UIImage.init(data:)), name)
                XCTAssertEqual(worn.size.width * worn.scale, kigurumi.photo.extent.width)
                let kept = XCTAttachment(image: worn)
                kept.name = "\(name)-\(mask.id)"
                kept.lifetime = .keepAlways
                add(kept)
            }
        }
    }

    /// The model in the app is a Core ML copy; Tools/hairmodel wrote down what the original says about this photo.
    func testTheHairModelSaysWhatTheOriginalSays() throws {
        let said = [UInt8](try Data(contentsOf: XCTUnwrap(Bundle(for: Self.self).url(forResource: "long-hair", withExtension: "bin"))))
        let chance = try XCTUnwrap(HairModel.chance(of: XCTUnwrap(CIImage(data: photo("long"))), width: 128, height: 128))
        let both = zip(chance, said).filter { $0 > 127 && $1 > 127 }.count, either = zip(chance, said).filter { $0 > 127 || $1 > 127 }.count
        XCTAssertGreaterThan(both, 900)
        XCTAssertGreaterThan(Double(both), 0.9 * Double(either))
    }

    /// The same for the model that knows clothes and skin (Tools/peoplemodel): clothes first, then skin, 64 by 64 each.
    func testThePeopleModelSaysWhatTheOriginalSays() throws {
        let said = [UInt8](try Data(contentsOf: XCTUnwrap(Bundle(for: Self.self).url(forResource: "long-people", withExtension: "bin"))))
        let parts = try XCTUnwrap(PeopleModel.parts(of: XCTUnwrap(CIImage(data: photo("long"))), width: 64, height: 64))
        for (name, now, then) in [("clothes", parts.clothes, Array(said[..<4096])), ("skin", parts.skin, Array(said[4096...]))] {
            let both = zip(now, then).filter { $0 > 127 && $1 > 127 }.count, either = zip(now, then).filter { $0 > 127 || $1 > 127 }.count
            XCTAssertGreaterThan(both, 300, name)
            XCTAssertGreaterThan(Double(both), 0.9 * Double(either), name)
        }
    }

    /// Hair is painted out with the real picture beside it, which takes the kernel made by Tools/remap.
    func testTheKernelThatMovesThePictureIsThere() throws {
        let remap = try XCTUnwrap(Kigurumi.remap)
        print("kernel that moves the picture:", remap.isMetal ? "Metal" : "old language (the Metal one did not load)")
    }

    func testAPhotoWithoutAFaceStaysAsItIs() throws {
        let blank = UIGraphicsImageRenderer(size: CGSize(width: 300, height: 400)).jpegData(withCompressionQuality: 0.9) {
            UIColor.systemTeal.setFill(); $0.fill(CGRect(x: 0, y: 0, width: 300, height: 400))
        }
        XCTAssertEqual(try XCTUnwrap(Kigurumi(photoData: blank)).faces.count, 0)
    }
}
