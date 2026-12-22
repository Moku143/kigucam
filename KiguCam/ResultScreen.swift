import Photos
import SwiftUI

struct ResultScreen: View {
    let photo: Data
    @Binding var mask: Mask
    let size: Double
    let retake: () -> Void

    private struct Made { let name: String, data: Data, picture: UIImage }
    /// Only for the share sheet; removed when this screen closes.
    private static let shared = FileManager.default.temporaryDirectory.appendingPathComponent("KiguCam.jpg")

    @State private var original: UIImage?
    /// For testing recognition: the photo with the hair that gets painted out in pink. Remove with "인식 보기".
    @State private var marked: UIImage?
    @State private var kigurumi: Kigurumi?
    @State private var made: Made?
    @State private var isWorking = true
    @State private var isSaved = false
    @State private var showsFaces = false
    @State private var message: String?

    var body: some View {
        VStack(spacing: 12) {
            picture.frame(maxWidth: .infinity, maxHeight: .infinity)
            Button(showsFaces ? "탈 보기" : "인식 보기") { showsFaces.toggle() }
                .font(.subheadline.weight(.heavy)).underline()
                .frame(minHeight: 44)
                .disabled(made == nil)
            // For testing: how the place of the hair gets filled on this phone. Remove with "인식 보기".
            if showsFaces {
                Text("지운 자리 메우기: " + (Kigurumi.remap.map { $0.isMetal ? "선명 (Metal)" : "선명 (예전 방식)" } ?? "흐림 (가져오기 실패)"))
                    .font(.callout.weight(.semibold)).foregroundStyle(.secondary)
            }
            if let message {
                Text(message).font(.callout.weight(.semibold)).multilineTextAlignment(.center)
            }
            MaskPicker(mask: $mask).disabled(kigurumi?.faces.isEmpty == true)
            HStack(spacing: 10) {
                Button("다시 찍기", action: retake).buttonStyle(Pill(isMain: false))
                Button(isSaved ? "저장했어요" : "사진에 저장") { Task { await save() } }
                    .buttonStyle(Pill(isMain: true))
                    .disabled(made == nil || isWorking || isSaved)
                if made != nil {
                    ShareLink(item: Self.shared) {
                        Image(systemName: "square.and.arrow.up").font(.headline.weight(.bold)).accessibilityLabel("공유")
                    }
                    .buttonStyle(Pill(isMain: false, isRound: true))
                    .disabled(isWorking)
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 12)
        .task(id: mask.id) { await wear() }
        .task(id: showsFaces) {
            guard showsFaces, marked == nil, let kigurumi else { return }
            marked = await Task.detached { kigurumi.hairMarked().flatMap { UIImage(data: $0) } }.value
        }
        .onChange(of: mask.id) { showsFaces = false }
        .onDisappear { try? FileManager.default.removeItem(at: Self.shared) }
        .sensoryFeedback(.success, trigger: isSaved) { _, now in now }
    }

    private var picture: some View {
        Image(uiImage: (showsFaces ? marked ?? original : made?.picture ?? original) ?? UIImage())
            .resizable().scaledToFit()
            .blur(radius: isWorking && made == nil ? 14 : 0)
            .overlay {
                if showsFaces, let kigurumi {
                    FaceMarks(faces: kigurumi.faces.map(\.points), photoSize: kigurumi.photo.extent.size)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 28, style: .continuous))
            .overlay {
                if isWorking {
                    ProgressView().controlSize(.large).tint(.white)
                        .padding(18).background(.black.opacity(0.45), in: Circle())
                        .accessibilityLabel("탈을 씌우는 중")
                }
            }
            .animation(.easeOut(duration: 0.25), value: isWorking)
            .accessibilityLabel(made.map { "\($0.name) 탈을 쓴 사진" } ?? "찍은 사진")
    }

    private func wear() async {
        if original == nil { original = UIImage(data: photo) }
        isWorking = true
        isSaved = false
        message = nil
        let (photo, mask, size, ready) = (photo, mask, size, kigurumi)
        let work = await Task.detached(priority: .userInitiated) { () -> (Kigurumi, Made?)? in
            guard let kigurumi = try? ready ?? Kigurumi(photoData: photo) else { return nil }
            guard !kigurumi.faces.isEmpty, let data = kigurumi.wearing(mask, size: size), let picture = UIImage(data: data) else { return (kigurumi, nil) }
            return (kigurumi, Made(name: mask.name, data: data, picture: picture.preparingForDisplay() ?? picture))
        }.value
        guard !Task.isCancelled else { return }
        kigurumi = work?.0
        made = work?.1
        isWorking = false
        if let made {
            try? made.data.write(to: Self.shared, options: .atomic)
            if kigurumi?.isTurnedAway == true { message = "고개를 많이 돌린 얼굴에는 탈을 씌우지 않아요. 조금만 앞을 봐 주세요." }
        } else {
            message = kigurumi?.faces.isEmpty == true ? "얼굴을 찾지 못했어요. 얼굴이 다 보이게 다시 찍어 주세요." : "탈을 씌우지 못했어요. 다시 찍어 주세요."
        }
    }

    private func save() async {
        guard let data = made?.data else { return }
        guard await PHPhotoLibrary.requestAuthorization(for: .addOnly) == .authorized else {
            message = "설정 > 키구캠에서 사진 추가를 허용하면 저장할 수 있어요."
            return
        }
        do {
            try await PHPhotoLibrary.shared().performChanges {
                PHAssetCreationRequest.forAsset().addResource(with: .photo, data: data, options: nil)
            }
            isSaved = true
        } catch {
            message = "저장하지 못했어요. 폰의 남은 용량을 확인해 주세요."
        }
    }
}

private struct Pill: ButtonStyle {
    let isMain: Bool
    var isRound = false
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.headline.weight(.heavy))
            .lineLimit(1).minimumScaleFactor(0.7)
            .frame(maxWidth: isRound ? 56 : .infinity, minHeight: 56)
            .foregroundStyle(isMain ? Color.white : Color.ink)
            .background(isMain ? Color.ink : Color.white.opacity(0.6), in: Capsule())
            .opacity(isEnabled ? (configuration.isPressed ? 0.7 : 1) : 0.45)
    }
}
