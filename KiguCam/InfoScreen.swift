import SwiftUI

struct InfoScreen: View {
    @Environment(\.dismiss) private var dismiss

    private let policy: [(String, String)] = [
        ("사진은 폰 밖으로 나가지 않아요", "얼굴을 찾고 탈을 씌우는 일은 모두 이 폰 안에서 합니다. 사진이나 얼굴 정보를 서버로 보내지 않고, 서버도 없습니다."),
        ("얼굴 정보를 저장하지 않아요", "탈의 위치를 맞추고 탈을 쓴 사람의 원래 얼굴과 머리카락을 가리려고, 카메라 화면과 찍은 사진에서 눈, 코, 입, 턱의 위치와 머리카락이 있는 자리를 잠깐 계산하고, 화면을 떠나면 지웁니다. 누구인지 알아보는 데 쓰지 않습니다."),
        ("카메라와 사진 권한", "카메라는 카메라 화면을 보여 주고 사진을 찍을 때, 사진 추가 권한은 저장 버튼을 눌렀을 때만 씁니다. 사진 보관함에 있는 다른 사진은 읽지 않습니다."),
        ("광고와 추적이 없어요", "광고, 분석 도구, 외부 회사의 추적 코드가 들어 있지 않습니다."),
    ]

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    ForEach(policy, id: \.0) { title, text in
                        VStack(alignment: .leading, spacing: 6) {
                            Text(title).font(.headline.weight(.heavy))
                            Text(text).font(.body).foregroundStyle(.secondary)
                        }
                    }
                    Text("머리카락을 찾는 데 Google MediaPipe의 머리카락 인식 모델(Apache License 2.0)을 씁니다.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                .padding(24)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .navigationTitle("개인정보 처리방침")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("닫기") { dismiss() } } }
        }
        .fontDesign(.rounded)
    }
}
