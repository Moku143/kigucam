import Foundation

/// The light on a face, measured in the photo, so the mask can be lit the same way.
struct Light: Equatable {
    var exposure = 1.0, red = 1.0, blue = 1.0
    var fromLeft = false
    /// How much darker the far side is (0 = the mask's own shading is enough).
    var falloff = 0.0
    /// The wearer's own skin as the photo has it: the mean of both cheeks, red, green and blue in linear light.
    /// Nothing when it was not measured. The neck under a mask is turned from this colour into the mask's.
    var skin = SIMD3<Double>(repeating: 0)

    /// `rgba` is a small sRGB copy of the photo, 4 bytes a pixel; the face points are in its pixels.
    static func measure(rgba: [UInt8], width: Int, height: Int, face: FacePoints) -> Light {
        func average(_ xs: Range<Int>, _ ys: Range<Int>) -> (r: Double, g: Double, b: Double, y: Double) {
            var (r, g, b, n) = (0.0, 0.0, 0.0, 0.0)
            for y in ys.clamped(to: 0..<height) {
                for x in xs.clamped(to: 0..<width) {
                    let i = (y * width + x) * 4
                    r += linear[Int(rgba[i])]; g += linear[Int(rgba[i + 1])]; b += linear[Int(rgba[i + 2])]; n += 1
                }
            }
            n = max(n, 1)
            return (r / n, g / n, b / n, (0.2126 * r + 0.7152 * g + 0.0722 * b) / n)
        }
        func cheek(_ eye: CGPoint) -> (r: Double, g: Double, b: Double, y: Double) {
            let x = Int((eye.x + face.mouth.x) / 2), y = Int((eye.y + face.mouth.y) / 2)
            let r = max(1, Int(face.size * 0.10))
            return average(x - r..<x + r + 1, y - r..<y + r + 1)
        }
        let left = cheek(face.leftEye), right = cheek(face.rightEye)
        let scene = average(0..<width, 0..<height)
        let skin = (g: left.g + right.g, b: left.b + right.b, y: (left.y + right.y) / 2)
        guard skin.g > 0.002, left.y > 0.0005, right.y > 0.0005 else { return Light(exposure: 0.3) }

        var light = Light()
        light.skin = SIMD3(left.r + right.r, left.g + right.g, left.b + right.b) / 2
        // Dark skin must not dim the mask, so the brighter of "face" and "whole photo" decides.
        light.exposure = min(max(pow(max(skin.y / 0.30, scene.y / 0.20), 0.7), 0.3), 1.06)
        // Skin of every tone has nearly the same blue-to-green ratio; what differs is the light's colour.
        light.blue = min(max(pow(skin.b / skin.g / 0.65, 0.4), 0.8), 1.05)
        light.red = pow(light.blue, -0.6)
        let side = log(right.y / left.y)
        light.fromLeft = side < 0
        light.falloff = min(max((abs(side) - 0.25) * 0.45, 0), 0.6)
        return light
    }

    private static let linear: [Double] = (0..<256).map {
        let v = Double($0) / 255
        return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
    }
}
