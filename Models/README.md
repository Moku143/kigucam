# Models

`Hair.mlpackage` finds hair in a picture. It is Google's MediaPipe hair segmentation model
(`hair_segmenter.tflite`, Apache License 2.0, see `LICENSE-MediaPipe.txt`), converted to Core ML by
`Tools/hairmodel/make.py`. The weights are unchanged; the layers only MediaPipe's own runner knows were rebuilt
from standard ones, and the model's unused fourth input was left out.

`Remap-*.metallib` is the small Core Image kernel of `Tools/remap/Remap.ci.metal`, made ready for iPhones, the
simulator and Macs by `.github/workflows/kernel.yml`. It moves the real picture beside the hair into the hair's place.
