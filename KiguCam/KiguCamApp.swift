import SwiftUI

@main
struct KiguCamApp: App {
    var body: some Scene {
        WindowGroup { RootView() }
    }
}

/// Camera, then the photo wearing the mask. Black like any camera: the picture is what there is to see.
struct RootView: View {
    @State private var camera = Camera()
    @State private var mask = Mask.all[0]
    @State private var size = Mask.all[0].ownSize
    @State private var photo = Self.testPhoto

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if let photo {
                ResultScreen(photo: photo, mask: worn, size: size) { self.photo = nil }
            } else {
                CameraScreen(camera: camera, mask: worn, size: $size) { photo = $0 }
            }
        }
        .foregroundStyle(.white)
        .tint(.yellow)
    }

    /// Choosing a mask sets the size it is made for in the same step: set a moment later, the photo screen
    /// would already have started drawing the new mask at the last one's size.
    private var worn: Binding<Mask> {
        Binding { mask } set: { mask = $0; size = $0.ownSize }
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
