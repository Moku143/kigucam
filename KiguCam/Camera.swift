import AVFoundation
import CoreImage
import Observation
import QuartzCore

/// The live camera: permission, front/back switch, the viewfinder with the masks on, taking a photo.
@Observable
final class Camera: NSObject {
    enum State { case starting, running, denied, unavailable }

    private(set) var state = State.starting
    /// How long one viewfinder frame takes on this phone, in thousandths of a second. For tuning; remove with the size slider.
    private(set) var frameTime = 0

    /// The viewfinder. Every video frame is drawn here with its masks already on, so a mask can never be a step behind its face.
    @ObservationIgnored let picture: CALayer = {
        let layer = CALayer()
        layer.contentsGravity = .resizeAspectFill
        layer.masksToBounds = true
        layer.actions = ["contents": NSNull(), "bounds": NSNull(), "position": NSNull()]      // no fading from one frame to the next
        return layer
    }()

    @ObservationIgnored private let session = AVCaptureSession()
    @ObservationIgnored private var position = AVCaptureDevice.Position.front
    @ObservationIgnored private let output = AVCapturePhotoOutput()
    @ObservationIgnored private let frames = AVCaptureVideoDataOutput()
    @ObservationIgnored private let queue = DispatchQueue(label: "camera")       // everything on the session happens here
    @ObservationIgnored private let video = DispatchQueue(label: "camera.video") // every video frame, and what the next two lines hold
    @ObservationIgnored private var follower = Follower()
    @ObservationIgnored private let hair = HairWatch()
    @ObservationIgnored private var spent = (time: 0.0, frames: 0)
    @ObservationIgnored private var look = (mask: Mask.all[0], size: Mask.all[0].ownSize)
    @ObservationIgnored private var rotation: AVCaptureDevice.RotationCoordinator?
    @ObservationIgnored private var waiting: CheckedContinuation<Data?, Never>?

    @MainActor
    func start() async {
        #if DEBUG
        if Self.testFrame != nil { state = .running; return }
        #endif
        DispatchQueue.global(qos: .userInitiated).async { HairModel.getReady(); PeopleModel.getReady() }
        guard await AVCaptureDevice.requestAccess(for: .video) else { state = .denied; return }
        state = await connect(position) ? .running : .unavailable
    }

    func stop() {
        queue.async { [session] in session.stopRunning() }
    }

    /// The mask shown in the viewfinder, and how big.
    func wear(_ mask: Mask, size: Double) {
        video.async { [self] in
            look = (mask, size)
            #if DEBUG
            if let frame = Self.testFrame { see(frame) }
            #endif
        }
    }

    @MainActor
    func flip() async {
        let other: AVCaptureDevice.Position = position == .front ? .back : .front
        if await connect(other) { position = other } else { _ = await connect(position) }
    }

    /// The photo as the camera file, or nil when it could not be taken.
    @MainActor
    func take() async -> Data? {
        let angle = rotation?.videoRotationAngleForHorizonLevelCapture ?? 90
        let mirror = position == .front                                           // like the viewfinder, as people see themselves
        return await withCheckedContinuation { done in
            queue.async { [self] in
                guard waiting == nil, session.isRunning, let connection = output.connection(with: .video) else { return done.resume(returning: nil) }
                if connection.isVideoRotationAngleSupported(angle) { connection.videoRotationAngle = angle }
                if connection.isVideoMirroringSupported {
                    connection.automaticallyAdjustsVideoMirroring = false
                    connection.isVideoMirrored = mirror
                }
                waiting = done
                output.capturePhoto(with: AVCapturePhotoSettings(), delegate: self)
            }
        }
    }

    @MainActor
    private func connect(_ position: AVCaptureDevice.Position) async -> Bool {
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position) else { return false }
        rotation = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: nil)
        return await withCheckedContinuation { done in
            queue.async { [self] in done.resume(returning: configure(device)) }
        }
    }

    private func configure(_ device: AVCaptureDevice) -> Bool {
        if (session.inputs.first as? AVCaptureDeviceInput)?.device != device {
            guard let input = try? AVCaptureDeviceInput(device: device) else { return false }
            session.beginConfiguration()
            defer { session.commitConfiguration() }
            session.inputs.forEach(session.removeInput)
            session.sessionPreset = .photo
            guard session.canAddInput(input) else { return false }
            session.addInput(input)
            if session.outputs.isEmpty {
                guard session.canAddOutput(output) else { return false }
                session.addOutput(output)
                guard session.canAddOutput(frames) else { return false }
                frames.setSampleBufferDelegate(self, queue: video)
                session.addOutput(frames)
            }
            // The video comes upright, and from the front camera as in a mirror: what is drawn is what people see.
            // shortcut: upright means the phone held upright, read the rotation coordinator if it has to follow a phone on its side
            if let connection = frames.connection(with: .video) {
                if connection.isVideoRotationAngleSupported(90) { connection.videoRotationAngle = 90 }
                if connection.isVideoMirroringSupported {
                    connection.automaticallyAdjustsVideoMirroring = false
                    connection.isVideoMirrored = device.position == .front
                }
            }
        }
        if !session.isRunning { session.startRunning() }
        return true
    }

    /// Finds the faces in one video frame, puts the masks on, and shows it.
    private func see(_ frame: CVPixelBuffer) {
        autoreleasepool {                                                         // or the pictures of many frames pile up in memory
            let start = DispatchTime.now().uptimeNanoseconds
            let worn = Kigurumi.live(frame, &follower, hair, in: look.mask, size: look.size)
            let fit = min(1, 1080 / worn.extent.width)                            // the screen shows no more than this
            let area = CGRect(x: 0, y: 0, width: (worn.extent.width * fit).rounded(.down), height: (worn.extent.height * fit).rounded(.down))
            guard let shown = Kigurumi.context.createCGImage(worn.transformed(by: CGAffineTransform(scaleX: fit, y: fit)), from: area) else { return }
            spent.time += 0.1 * (Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6 - spent.time)
            spent.frames += 1
            let time = spent.frames % 15 == 0 ? Int(spent.time.rounded()) : nil    // said twice a second or so
            DispatchQueue.main.async { [self] in
                picture.contents = shown
                if let time { frameTime = time }
            }
        }
    }

    #if DEBUG
    /// UI tests hand a picture over as the video, because the simulator has no camera.
    private static let testFrame: CVPixelBuffer? = {
        guard let path = ProcessInfo.processInfo.environment["TEST_FRAME"], let image = CIImage(contentsOf: URL(fileURLWithPath: path)) else { return nil }
        var made: CVPixelBuffer?
        guard CVPixelBufferCreate(nil, Int(image.extent.width), Int(image.extent.height), kCVPixelFormatType_32BGRA,
                                  [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary, &made) == kCVReturnSuccess,
              let frame = made else { return nil }
        Kigurumi.context.render(image, to: frame)
        return frame
    }()
    #endif
}

extension Camera: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        if let frame = CMSampleBufferGetImageBuffer(sampleBuffer) { see(frame) }
    }
}

extension Camera: AVCapturePhotoCaptureDelegate {
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        finish(error == nil ? photo.fileDataRepresentation() : nil)
    }

    /// Always comes last, also when no photo was made.
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings, error: Error?) {
        finish(nil)
    }

    private func finish(_ data: Data?) {
        queue.async { [self] in
            waiting?.resume(returning: data)
            waiting = nil
        }
    }
}
