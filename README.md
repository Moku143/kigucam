# 키구캠 (임시 이름)

카메라에 비친 얼굴에 앱에 내장된 키구루미 탈을 바로 씌워 보여 주고, 그대로 사진을 찍는 아이폰 카메라 앱입니다. iOS 17 이상, 아이폰 세로 화면.
서버가 없고, 얼굴 인식과 합성은 전부 폰 안에서 합니다.

지금은 **인식 테스트 단계**입니다. 들어 있는 탈 4종은 위치가 맞는지 보기 위한 임시 탈이고, 진짜 탈은 따로 디자인해서 바꿉니다.
카메라 화면에서 탈이 얼굴을 따라다니고, 고개를 좌우로 45도 넘게 돌리면 벗겨집니다. 탈을 쓴 사람의 원래 머리는 얼굴과 머리카락까지 통째로 지우고 그 위에 탈을 씌웁니다. 그래서 탈이 머리보다 작아도 귀나 이마, 긴 머리카락이 탈 옆으로 나오지 않습니다.
카메라 화면 아래쪽의 "탈 크기" 60~100 버튼은 맞는 크기를 찾기 위한 임시 기능이고, 오른쪽 위의 숫자(ms)는 그 폰에서 한 장면을 그리는 데 걸리는 시간입니다.
찍은 뒤 "인식 보기"를 누르면 앱이 읽은 눈·코·입·턱 위치와 Apple Vision이 알려 준 고개 각도, 지울 머리 자리(분홍색)가 사진 위에 표시됩니다.

## 흐름

1. 카메라 영상의 장면마다 Apple Vision으로 얼굴을 찾아 눈·코·입·턱 위치를 읽습니다 (`Camera`, `Kigurumi`)
2. 앞 장면의 얼굴과 이어서 떨림을 줄이고, 탈이 깜빡이지 않게 합니다 (`Follow`)
3. 탈을 쓸 사람의 머리를 지웁니다. 지울 자리는 얼굴 둘레(입 아래 턱과 목은 남김)와 머리카락입니다. 머리카락은 머리카락 모델(`HairModel`, `Models/Hair.mlpackage`)이 찾습니다. 모델은 사진 전체를 한 번 보고, 탈을 쓸 머리마다 그 둘레만 가까이서 한 번 더 봅니다 (전체만 보면 긴 머리카락 끝을, 가까이서만 보면 다른 가닥을 놓칩니다). 지우는 것은 머리카락과 머리뿐이고 배경은 건드리지 않습니다: 모델이 머리카락이라고 본 칸(절반 넘게 믿는 칸)만 머리카락으로 치고, 약하게만 믿는 칸(그림자, 옷깃, 뒤에 걸린 어두운 옷)과 색만 비슷한 칸은 그대로 둡니다. 그래서 긴 가닥 끝이 조금 남을 수 있습니다. 턱 아래 목은 모델이 뭐라고 하든 지우지 않습니다. 여기에 애플의 사람 윤곽 모델(Vision의 `VNGeneratePersonSegmentationRequest`, `PersonModel`)을 겹쳐 봅니다. 머리카락과 머리는 사람의 일부이므로, 사람 윤곽(가는 머리카락 몫으로 조금 넓힘) 밖에 있는 칸은 머리카락 모델이 확신해도, 머리 모양 타원 안이어도 지우지 않습니다. 윤곽이 그 얼굴을 놓쳤으면 윤곽 없이 위 규칙만 씁니다. 지운 자리는 사진의 다른 곳에 있는 진짜 배경·옷 조각을 뒤집거나 휘지 않고 그대로 옮겨 채웁니다. 구멍 가장자리에서 안쪽으로 한 칸씩, 이미 놓인 둘레와 가장 닮은 자리를 고르되 이웃 칸이 고른 자리의 옆자리를 먼저 봐서 조각이 크게 이어지게 합니다 (Efros·Leung 1999, Ashikhmin 2001 방식). 조각과 조각이 만나는 자리는 서로 조금씩 섞어서 이음매가 금처럼 보이지 않게 하고(무늬가 그대로 이어지는 자리는 건드리지 않음), 가져올 데가 없는 곳만 주변 색을 번지게 해서 메웁니다. 카메라 화면에서는 이 계산을 장면마다 하지 않고 따로 돌려, 가장 최근 답을 머리가 움직인 만큼 옮겨 씁니다 (`Hair`, `HairWatch`, `Kigurumi.headless`, 그림을 옮기는 Core Image 커널은 `Tools/remap` → `Models/Remap-*.metallib`) 옷도 지우지 않습니다: 사람 분할 모델(`PeopleModel`, `Models/People.mlpackage`)이 옷이라고 본 칸은 눈높이 아래에서는 머리카락 모델이 확신해도 그대로 둡니다. 턱까지 올라온 어두운 옷깃이나 후드를 머리카락 모델이 머리카락으로 잡는 일이 있어서입니다.
4. 55개 각도로 그려 둔 탈 그림 중 가장 잘 맞는 것을 골라 크기·기울기·위치를 맞춥니다 (`MaskFit`)
5. 얼굴에 닿은 빛의 밝기·색·방향을 재서 탈에도 똑같이 적용합니다 (`Light`)
6. 탈을 씌운 장면을 화면에 그립니다. 찍으면 원본 크기 사진에 같은 방법으로 다시 씌웁니다 (`CameraScreen`)
7. 결과 화면에서 다른 탈로 바꾸고, 저장하거나 공유합니다 (`ResultScreen`)

머리카락 모델은 Google MediaPipe의 hair segmentation 모델(Apache License 2.0)을 `Tools/hairmodel/make.py`로 Core ML로 옮긴 것입니다. 앱에는 다른 회사의 실행 코드가 들어가지 않고, 모델 파일만 들어갑니다. 사람 분할 모델도 Google MediaPipe의 selfie multiclass 모델(배경·머리카락·몸 피부·얼굴 피부·옷·기타, Apache License 2.0)을 `Tools/peoplemodel/make.py`로 옮긴 것이고, 앱은 그 답 가운데 옷과 피부 두 가지를 받습니다.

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

### 그린 머리를 입체로 바꿔 만드는 탈 (`하나`, `두리`)

`하나`와 `두리`는 직접 뽑은 캐릭터 그림을 입체로 바꿔서 만든 탈입니다. `Tools/headmaker`가 그 순서를 담고 있습니다.

1. 같은 머리를 정면·반측면·옆·뒤로 그린 그림 한 장을 `views.py`로 네모난 그림 여러 장으로 자릅니다 (오른쪽은 왼쪽을 뒤집은 것).
2. 정면·뒤·왼쪽·오른쪽 네 장을 그림→입체 변환(Hunyuan3D)에 넣어 `.glb` 파일을 받습니다.
3. `load.py`로 읽고, `head.py find`로 눈·코끝·턱을 찾아 탈의 자리(눈높이 0, 턱 −10cm)에 세웁니다.
4. `cut.py`가 쓰는 사람 몫인 목과, 변환기가 머리카락 사이에 채워 넣은 가슴판을 잘라냅니다.
5. `paint.py`가 입체의 얼굴 칠(눈 둘레와 앞머리 밑이 번져 있음)을 정면 그림으로 다시 입히고, 머리카락과 피부색을 그림에 맞춥니다.
6. `head.py build`가 55방향 그림과 `mask.json`을 `Masks/`에 씁니다. 턱 아래 긴 머리카락은 고개를 따라 덜 돌고, 쓰는 사람의 목·어깨·가슴 뒤로 가는 머리카락은 가려집니다.
   탈의 턱에서 3.5cm 아래까지는 탈 안쪽(그늘)이 보이고, 쓰는 사람의 목은 그 아래에서 나옵니다. 탈 그림에는 그늘을 그려 넣지 않습니다(`NECKSHADE=0`으로 굽습니다). 그림에 붙박이로 넣은 그늘은 옷깃 위든 허공이든 가리지 않고 떠서, 그늘은 앱이 피부 위에만 얹기로 했습니다.

```
cd Tools/headmaker
pip install trimesh
python3 views.py 그림.png hair
python3 load.py 받은파일.glb hair && python3 head.py hair find && python3 cut.py hair
python3 paint.py hair work/hair_front.png
COLOR='#B5573A' ORDER=-1 python3 head.py hair build hana 하나
```

`두리`처럼 목 둘레에 머리카락이 없는 머리는 이렇게 굽습니다. 변환기가 목에 둘러 준 옷깃은 `COLLAR=8.6 python3 cut.py`로 잘라내고, `TORSO=0`으로 양갈래가 어깨 앞에 걸리게 합니다. 턱 옆선이 드러나는 머리는 `JAWSOFT=14 JAW=.8 python3 paint.py`로 턱 밑 칠의 경계를 풀어 줍니다. (턱 바로 밑을 진한 그늘로 가리는 `JAWDEEP` 계열 옵션은 남아 있지만 쓰지 않습니다.)
눈과 머리카락 색이 다른 머리는 `IRIS=green`(또는 `blue`, 기본은 보라), `HAIR=dark`(검정·남색, 기본은 갈색 계열)를 앞에 붙여 돌립니다 (`tones.py`).
`mask.json`의 `wornSize`는 그 탈을 고르면 맞춰지는 크기입니다 (없으면 80%). 그림 비율 그대로 써야 하는 탈은 1로 둡니다.
그림과 `.glb` 원본은 저장소에 넣지 않았습니다 (`work/`는 git에서 빠집니다).

임시 탈 4종도 이 프로젝트를 위해 새로 만든 것입니다. 기존 애니메이션 캐릭터를 본뜬 탈은 App Store 심사에서 거절될 수 있으니 넣지 마세요.
시험 사진(`KiguCamTests/Photos`)의 사람은 MakeHuman(CC0)으로 만든 가상 인물입니다. `shelf`와 `window`는 배경이 또렷한 방 안 사진으로, 그 배경도 직접 그려 넣은 것입니다 (책장·문·시계·창문).

## App Store에 내기 전에

- 임시 탈을 진짜 탈로 바꾸기
- 인식 점 표시 빼기 (`FaceMarks.swift`와 `ResultScreen`의 "인식 보기" 버튼, 그 아래 "지운 자리 메우기" 글자)
- "탈 크기" 버튼과 장면 시간 숫자 빼기 (`CameraScreen`의 `sizes`, `Camera.frameTime`), 정한 크기는 `Mask.usualSize`에 적기
- 지울 머리 자리 표시 빼기 (`Kigurumi.hairMarked`, `ResultScreen`의 `marked`)
- `docs/privacy.html`을 인터넷에 올리고 그 주소를 App Store Connect의 개인정보 처리방침 칸에 넣기
- 앱 개인정보 항목은 "데이터를 수집하지 않음"
