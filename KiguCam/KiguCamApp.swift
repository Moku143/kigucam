import SwiftUI

@main
struct KiguCamApp: App {
    var body: some Scene {
        WindowGroup { RootView() }
    }
}

/// Camera, then the photo wearing the mask. The whole screen takes the colour of the chosen mask.
struct RootView: View {
    @State private var camera = Camera()
    @State private var mask = Mask.all[0]
    @State private var size = Mask.usualSize
    @State private var photo = Self.testPhoto

    var body: some View {
        ZStack {
            mask.background.ignoresSafeArea()
                .animation(.easeInOut(duration: 0.3), value: mask.id)
            if let photo {
                ResultScreen(photo: photo, mask: $mask, size: size) { self.photo = nil }
            } else {
                CameraScreen(camera: camera, mask: $mask, size: $size) { photo = $0 }
            }
        }
        .foregroundStyle(Color.ink)
        .tint(Color.ink)
        .fontDesign(.rounded)
    }

    /// UI tests hand a picture over, because the simulator has no camera.
    private static var testPhoto: Data? {
        #if DEBUG
        ProcessInfo.processInfo.environment["TEST_PHOTO"].flatMap { FileManager.default.contents(atPath: $0) }
        #else
        nil
        #endif
    }
}

extension Color {
    static let ink = Color(red: 0.16, green: 0.10, blue: 0.13)
}

extension Mask {
    var background: Color {
        let v = Int(color.dropFirst(), radix: 16) ?? 0xFFFFFF
        return Color(red: Double(v >> 16) / 255, green: Double(v >> 8 & 255) / 255, blue: Double(v & 255) / 255)
    }
}
