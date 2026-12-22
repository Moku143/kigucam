import SwiftUI

struct CameraScreen: View {
    let camera: Camera
    @Binding var mask: Mask
    @Binding var size: Double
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
                .overlay(alignment: .bottom) { if camera.state == .running { sizeSlider } }
                .clipShape(RoundedRectangle(cornerRadius: 28, style: .continuous))
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            MaskPicker(mask: $mask)
            shutter
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 12)
        .task { await camera.start() }
        .onChange(of: mask.id, initial: true) { camera.wear(mask, size: size) }
        .onChange(of: size) { camera.wear(mask, size: size) }
        .onDisappear { camera.stop() }
        .sheet(isPresented: $showsInfo) { InfoScreen() }
    }

    @ViewBuilder private var viewfinder: some View {
        switch camera.state {
        case .starting:
            Color.black
        case .running:
            Viewfinder(picture: camera.picture).accessibilityLabel("탈을 쓴 카메라 화면")
        case .denied:
            Notice(text: "카메라를 허용해야 사진을 찍을 수 있어요.") {
                Link("설정에서 허용하기", destination: URL(string: UIApplication.openSettingsURLString)!)
            }
        case .unavailable:
            Notice(text: "이 기기에서는 카메라를 쓸 수 없어요.") { EmptyView() }
        }
    }

    /// For finding the right size on a real phone while the masks are being designed, with the time one frame takes
    /// on that phone. Remove before the store release.
    private var sizeSlider: some View {
        HStack(spacing: 10) {
            Text(verbatim: "탈 크기 \(Int((size * 100).rounded()))% · \(camera.frameTime)ms").font(.footnote.weight(.heavy)).monospacedDigit()
            Slider(value: $size, in: 0.6...1.1, step: 0.05).accessibilityLabel("탈 크기")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 4)
        .background(.white.opacity(0.7), in: Capsule())
        .padding(10)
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
    let picture: CALayer

    final class Screen: UIView {
        override func layoutSubviews() {
            super.layoutSubviews()
            layer.sublayers?.forEach { $0.frame = bounds }
        }
    }

    func makeUIView(context: Context) -> Screen {
        let view = Screen()
        view.backgroundColor = .black
        view.layer.addSublayer(picture)
        return view
    }

    func updateUIView(_ view: Screen, context: Context) {}
}
