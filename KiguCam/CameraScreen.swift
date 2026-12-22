import AVFoundation
import SwiftUI

struct CameraScreen: View {
    let camera: Camera
    @Binding var mask: Mask
    let onPhoto: (Data) -> Void

    @State private var showsInfo = false
    @State private var isTaking = false

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                RoundButton(symbol: "info", label: "앱 정보와 개인정보 안내") { showsInfo = true }
                Spacer()
                Text("키구캠").font(.title3.weight(.heavy))
                Spacer()
                RoundButton(symbol: "arrow.triangle.2.circlepath", label: "앞뒤 카메라 바꾸기") { Task { await camera.flip() } }
                    .disabled(camera.state != .running)
            }
            viewfinder
                .aspectRatio(3 / 4, contentMode: .fit)
                .clipShape(RoundedRectangle(cornerRadius: 28, style: .continuous))
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            MaskPicker(mask: $mask)
            shutter
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 12)
        .task { await camera.start() }
        .onDisappear { camera.stop() }
        .sheet(isPresented: $showsInfo) { InfoScreen() }
    }

    @ViewBuilder private var viewfinder: some View {
        switch camera.state {
        case .starting:
            Color.black
        case .running:
            Viewfinder(session: camera.session)
        case .denied:
            Notice(text: "카메라를 허용해야 사진을 찍을 수 있어요.") {
                Link("설정에서 허용하기", destination: URL(string: UIApplication.openSettingsURLString)!)
            }
        case .unavailable:
            Notice(text: "이 기기에서는 카메라를 쓸 수 없어요.") { EmptyView() }
        }
    }

    private var shutter: some View {
        Button {
            isTaking = true
            Task {
                if let data = await camera.take() { onPhoto(data) }
                isTaking = false
            }
        } label: {
            Circle().fill(.white)
                .padding(6)
                .overlay(Circle().strokeBorder(Color.ink, lineWidth: 4))
                .frame(width: 76, height: 76)
        }
        .disabled(isTaking || camera.state != .running)
        .opacity(camera.state == .running ? 1 : 0.4)
        .sensoryFeedback(.impact, trigger: isTaking) { _, now in now }
        .accessibilityLabel("사진 찍기")
    }
}

struct RoundButton: View {
    let symbol, label: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.headline.weight(.bold))
                .frame(width: 44, height: 44)
                .background(.white.opacity(0.55), in: Circle())
        }
        .accessibilityLabel(label)
    }
}

private struct Notice<Action: View>: View {
    let text: String
    @ViewBuilder let action: Action

    var body: some View {
        VStack(spacing: 14) {
            Text(text).font(.headline).multilineTextAlignment(.center)
            action.font(.headline.weight(.heavy)).underline()
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(.white.opacity(0.6))
    }
}

private struct Viewfinder: UIViewRepresentable {
    let session: AVCaptureSession

    final class Preview: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    }

    func makeUIView(context: Context) -> Preview {
        let view = Preview()
        let layer = view.layer as! AVCaptureVideoPreviewLayer
        layer.session = session
        layer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ view: Preview, context: Context) {}
}
