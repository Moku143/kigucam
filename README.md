# 키구캠 (임시 이름)

찍은 사진 속 얼굴을 앱에 내장된 키구루미 탈로 바꾸는 아이폰 카메라 앱입니다. iOS 17 이상, 아이폰 세로 화면.
서버가 없고, 얼굴 인식과 합성은 전부 폰 안에서 합니다.

지금은 **인식 테스트 단계**입니다. 들어 있는 탈 4종은 위치가 맞는지 보기 위한 임시 탈이고, 진짜 탈은 따로 디자인해서 바꿉니다.
사진을 찍으면 앱이 읽은 눈·코·입·턱 위치와 Apple Vision이 알려 준 고개 각도가 사진 위에 먼저 표시됩니다. "탈 보기"를 누르거나 탈을 고르면 임시 탈을 씌워 봅니다.

## 흐름

1. 탈을 고르고 찍습니다 (`CameraScreen`, `Camera`)
2. Apple Vision으로 얼굴을 찾아 눈·코·입·턱 위치를 읽습니다 (`Kigurumi`)
3. 55개 각도로 그려 둔 탈 그림 중 가장 잘 맞는 것을 골라 크기·기울기·위치를 맞춥니다 (`MaskFit`)
4. 얼굴에 닿은 빛의 밝기·색·방향을 재서 탈에도 똑같이 적용합니다 (`Light`)
5. 결과 화면에서 다른 탈로 바꾸고, 저장하거나 공유합니다 (`ResultScreen`)

## Mac 없이 빌드하기 (GitHub Actions)

- **iOS build**: 올릴 때마다 맥 서버에서 앱을 만들고, 시험 사진에 모든 탈을 씌워 보고, 화면을 찍어 `ci-output` 브랜치에 남깁니다.
- **TestFlight**: 직접 실행합니다. 저장소 비밀값 1개(`ASC_KEY_P8`, `AuthKey_678CKLCH45.p8` 파일의 내용 전체)가 필요합니다.
  번들 ID는 `app.kigurumicam.ios`입니다. 이름은 App Store Connect와 `project.yml`의 `CFBundleDisplayName`에서 바꿉니다.

## 탈 추가하기

`Masks/` 안의 폴더 하나가 탈 하나입니다. `Tools/maskmaker/masks.py`에 새 탈을 적고 아래처럼 만들면 앱이 알아서 읽습니다.

```
cd Tools/maskmaker
pip install numpy scipy opencv-python pillow cairocffi scikit-image
gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o librender.so render.c -lm
python3 build.py 새탈이름
```

임시 탈 4종도 이 프로젝트를 위해 새로 만든 것입니다. 기존 애니메이션 캐릭터를 본뜬 탈은 App Store 심사에서 거절될 수 있으니 넣지 마세요.
시험 사진(`KiguCamTests/Photos`)의 사람은 MakeHuman(CC0)으로 만든 가상 인물입니다.

## App Store에 내기 전에

- 임시 탈을 진짜 탈로 바꾸기
- 인식 점 표시 빼기 (`FaceMarks.swift`와 `ResultScreen`의 "인식 보기" 버튼)
- `docs/privacy.html`을 인터넷에 올리고 그 주소를 App Store Connect의 개인정보 처리방침 칸에 넣기
- 앱 개인정보 항목은 "데이터를 수집하지 않음"
