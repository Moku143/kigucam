import AVFoundation
import Observation

/// The live camera: permission, front/back switch, taking a photo.
@Observable
final class Camera: NSObject {
    enum State { case starting, running, denied, unavailable }

    private(set) var state = State.starting

    @ObservationIgnored let session = AVCaptureSession()
    @ObservationIgnored private var position = AVCaptureDevice.Position.front
    @ObservationIgnored private let output = AVCapturePhotoOutput()
    @ObservationIgnored private let queue = DispatchQueue(label: "camera")       // everything on the session happens here
    @ObservationIgnored private var rotation: AVCaptureDevice.RotationCoordinator?
    @ObservationIgnored private var waiting: CheckedContinuation<Data?, Never>?

    @MainActor
    func start() async {
        guard await AVCaptureDevice.requestAccess(for: .video) else { state = .denied; return }
        state = await connect(position) ? .running : .unavailable
    }

    func stop() {
        queue.async { [session] in session.stopRunning() }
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
        let mirror = position == .front                                           // like the preview, as people see themselves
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
            }
        }
        if !session.isRunning { session.startRunning() }
        return true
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
