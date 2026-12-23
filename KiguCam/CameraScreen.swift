import SwiftUI

struct CameraScreen: View {
    let camera: Camera
    @Binding var mask: Mask
    @Binding var size: Double
    let onPhoto: (Data) -> Void

    @State private var showsInfo = false
    @State private var isTaking = false

    // Laid out like the phone's own camera: black, the picture across the whole width, the shutter under it.
    var body: some View {
        VStack(spacing: 0) {
            // For testing: the time one frame takes on this phone. Remove before the store release.
            Text(verbatim: "\(camera.frameTime)ms")
                .font(.caption.weight(.medium)).monospacedDigit()
                .foregroundStyle(.white.opacity(0.6))
                .frame(maxWidth: .infinity, minHeight: 44, alignment: .trailing)
                .padding(.horizontal, 16)
                .opacity(camera.state == .running ? 1 : 0)
                .accessibilityLabel("장면 하나에 \(camera.frameTime)밀리초")
            viewfinder
                .aspectRatio(3 / 4, contentMode: .fit)
                .overlay(alignment: .bottom) { if camera.state == .running { sizes } }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            MaskPicker(mask: $mask).padding(.vertical, 10)
            HStack {
                RoundButton(symbol: "info", label: "앱 정보와 개인정보 안내") { showsInfo = true }
                Spacer()
                shutter
                Spacer()
                RoundButton(symbol: "arrow.triangle.2.circlepath", label: "앞뒤 카메라 바꾸기") { Task { await camera.flip() } }
                    .disabled(camera.state != .running)
            }
            .padding(.horizontal, 28)
            .padding(.bottom, 8)
        }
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

    /// For finding the right size on a real phone while the masks are being designed: where a camera has its
    /// zoom steps. Remove before the store release.
    private var sizes: some View {
        HStack(spacing: 0) {
            Text("탈 크기").font(.caption2.weight(.semibold)).foregroundStyle(.white.opacity(0.8)).padding(.leading, 14)
            ForEach([0.6, 0.7, 0.8, 0.9, 1.0], id: \.self) { step in
                let chosen = abs(size - step) < 0.01
                let percent = Int((step * 100).rounded())
                Button { size = step } label: {
                    Text(verbatim: chosen ? "\(percent)%" : "\(percent)")
                        .font(chosen ? Font.footnote.weight(.bold) : Font.caption.weight(.semibold)).monospacedDigit()
                        .foregroundStyle(chosen ? Color.yellow : Color.white)
                        .frame(width: 44, height: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("탈 크기 \(percent)%")
                .accessibilityAddTraits(chosen ? .isSelected : [])
            }
        }
        .padding(.trailing, 6)
        .background(.black.opacity(0.5), in: Capsule())
        .padding(.bottom, 10)
        .dynamicTypeSize(...DynamicTypeSize.xLarge)
        .sensoryFeedback(.selection, trigger: size)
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
                .padding(7)
                .overlay(Circle().strokeBorder(.white, lineWidth: 3))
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
                .font(.body.weight(.semibold))
                .foregroundStyle(.white)
                .frame(width: 48, height: 48)
                .background(.white.opacity(0.16), in: Circle())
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
            action.font(.headline)
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(white: 0.11))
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
