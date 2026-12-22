import SwiftUI

/// The built-in masks in a row; the chosen one stands taller.
struct MaskPicker: View {
    @Binding var mask: Mask

    private static let heads = Dictionary(uniqueKeysWithValues: Mask.all.map { ($0.id, $0.thumbnail ?? UIImage()) })

    var body: some View {
        // shortcut: a plain row fits five masks, make it scroll when there are more
        HStack(alignment: .bottom, spacing: 0) {
            ForEach(Mask.all) { item in
                let chosen = item.id == mask.id
                Button { mask = item } label: {
                    VStack(spacing: 2) {
                        Image(uiImage: Self.heads[item.id]!)
                            .resizable().scaledToFit()
                            .frame(height: chosen ? 82 : 60)
                        Text(item.name)
                            .font(.footnote.weight(chosen ? .heavy : .medium))
                    }
                    .frame(maxWidth: .infinity)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("\(item.name) 탈")
                .accessibilityAddTraits(chosen ? .isSelected : [])
            }
        }
        .frame(height: 110, alignment: .bottom)
        .animation(.spring(response: 0.3, dampingFraction: 0.6), value: mask.id)
        .sensoryFeedback(.selection, trigger: mask.id)
    }
}

extension Mask {
    var thumbnail: UIImage? { UIImage(contentsOfFile: url("thumb.webp").path) }
}
