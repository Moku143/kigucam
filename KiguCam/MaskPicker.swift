import SwiftUI

/// The built-in masks in a row, as a camera has its modes; the chosen one is ringed in yellow.
struct MaskPicker: View {
    @Binding var mask: Mask

    private static let heads = Dictionary(uniqueKeysWithValues: Mask.all.map { ($0.id, $0.thumbnail ?? UIImage()) })

    var body: some View {
        // shortcut: a plain row fits five masks, make it scroll when there are more
        HStack(spacing: 14) {
            ForEach(Mask.all) { item in
                let chosen = item.id == mask.id
                Button { mask = item } label: {
                    VStack(spacing: 4) {
                        Image(uiImage: Self.heads[item.id]!)
                            .resizable().scaledToFit()
                            .padding(5)
                            .frame(width: 58, height: 58)
                            .background(.white.opacity(0.12), in: Circle())
                            .overlay(Circle().strokeBorder(chosen ? Color.yellow : Color.clear, lineWidth: 2.5))
                        Text(item.name)
                            .font(.caption.weight(chosen ? .semibold : .regular))
                            .foregroundStyle(chosen ? Color.yellow : Color.white.opacity(0.85))
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("\(item.name) 탈")
                .accessibilityAddTraits(chosen ? .isSelected : [])
            }
        }
        .sensoryFeedback(.selection, trigger: mask.id)
    }
}

extension Mask {
    var thumbnail: UIImage? { UIImage(contentsOfFile: url("thumb.webp").path) }
}
