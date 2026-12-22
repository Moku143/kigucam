import SwiftUI

/// For testing recognition: the five points read on each face, and the head angles as Vision reports them.
/// Remove before the store release.
struct FaceMarks: View {
    let faces: [FacePoints]
    let photoSize: CGSize

    var body: some View {
        Canvas { context, size in
            let scale = size.width / photoSize.width
            for (number, face) in faces.enumerated() {
                let p = face.all.map { CGPoint(x: $0.x * scale, y: $0.y * scale) }
                var lines = Path()
                lines.move(to: p[0])
                lines.addLine(to: p[1])
                lines.move(to: CGPoint(x: (p[0].x + p[1].x) / 2, y: (p[0].y + p[1].y) / 2))
                p[2...].forEach { lines.addLine(to: $0) }
                context.stroke(lines, with: .color(.white), lineWidth: 2)
                for q in p {
                    context.fill(Path(ellipseIn: CGRect(x: q.x - 5, y: q.y - 5, width: 10, height: 10)), with: .color(.red))
                }
                let angles = [("좌우", face.yaw), ("위아래", face.pitch)].map { "\($0) \($1.map { String(Int($0.rounded())) } ?? "?")°" }
                context.draw(Text("\(number + 1)번  \(angles.joined(separator: "  "))").font(.footnote.bold()).foregroundStyle(Color.white),
                             at: CGPoint(x: p[4].x, y: p[4].y + 20))
            }
        }
    }
}
