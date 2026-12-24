"""Makes Models/People.mlpackage, the model that tells the app what in a picture is clothes and what is skin, from
MediaPipe's six-class selfie model (background, hair, body skin, face skin, clothes, other things worn).

    pip install tflite onnx onnxruntime coremltools opencv-python numpy mediapipe
    curl -LO https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite
    python3 Tools/peoplemodel/make.py selfie_multiclass_256x256.tflite Models/People.mlpackage KiguCamTests/Photos/long.jpg KiguCamTests/Photos/long-people.bin

Why the app wants it: the hair model only knows "hair" and "not hair", and takes a dark collar that comes up to the chin
for hair. This one has a word for clothes. It also says where skin is, for the neck under a mask.

The model (Apache License 2.0) is read into a plain list of layers and rebuilt twice, like the hair model
(Tools/hairmodel): as ONNX, which runs anywhere and is compared here with MediaPipe's own runner, and as Core ML for
the app. The ONNX copy also writes the answer the Mac check (Tools/maccheck) holds the Core ML copy to.

Layout: TFLite is height-width-channels and its reshapes and transposes count on that, so both copies keep that
layout and only turn a tensor to channels-first for the layers that need it (convolutions, resizes) and back.
"""
import numpy as np
import tflite

SIDE, CLASSES = 256, 6
CLOTHES, SKIN = 4, (2, 3)


def layers(path):
    buf = open(path, 'rb').read()
    m = tflite.Model.GetRootAsModel(buf, 0)
    g = m.Subgraphs(0)
    names = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith('_')}
    relu = {tflite.ActivationFunctionType.NONE: False, tflite.ActivationFunctionType.RELU: True}
    shape = lambda i: [g.Tensors(i).Shape(j) for j in range(g.Tensors(i).ShapeLength())]

    def const(i):
        t = g.Tensors(i)
        raw = m.Buffers(t.Buffer()).DataAsNumpy()
        if isinstance(raw, int):
            return None                                                                # not a constant: made by a layer
        kind = {tflite.TensorType.FLOAT32: np.float32, tflite.TensorType.INT32: np.int32}[t.Type()]
        return np.frombuffer(raw.tobytes(), kind).reshape(shape(i)).copy()

    def same(size, k, s):
        """TensorFlow's SAME padding: the output is ceil(size / step) long, and an odd cell goes at the far end."""
        total = max((-(-size // s) - 1) * s + k - size, 0)
        return total // 2, total - total // 2

    out = []
    for n in range(g.OperatorsLength()):
        op = g.Operators(n)
        code = m.OperatorCodes(op.OpcodeIndex())
        kind = names[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
        ins = [op.Inputs(j) for j in range(op.InputsLength())]
        y = op.Outputs(0)
        opts = lambda o: (o.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos), o)[1]
        if kind in ('CONV_2D', 'DEPTHWISE_CONV_2D'):
            deep = kind == 'DEPTHWISE_CONV_2D'
            o = opts(tflite.DepthwiseConv2DOptions() if deep else tflite.Conv2DOptions())
            assert o.StrideH() == o.StrideW() and o.DilationHFactor() == o.DilationWFactor() == 1 and (not deep or o.DepthMultiplier() == 1)
            w = const(ins[1])
            w = w.transpose(3, 0, 1, 2) if deep else w.transpose(0, 3, 1, 2)          # -> out, in/groups, h, w
            k, s = w.shape[2], o.StrideH()
            h, wd = shape(ins[0])[1:3]
            (top, bottom), (left, right) = (same(h, k, s), same(wd, k, s)) if o.Padding() == tflite.Padding.SAME else ((0, 0), (0, 0))
            out.append(dict(kind='conv', x=ins[0], y=y, w=w, b=const(ins[2]), stride=s, pad=(top, left, bottom, right), groups=w.shape[0] if deep else 1,
                            relu=relu[o.FusedActivationFunction()]))
        elif kind == 'TRANSPOSE_CONV':
            o = opts(tflite.TransposeConvOptions())
            w = const(ins[1])                                                          # out, h, w, in
            assert w.shape[1:3] == (2, 2) and o.StrideH() == o.StrideW() == 2 and relu[o.FusedActivationFunction()] is False   # twice the size, nothing to cut
            out.append(dict(kind='deconv', x=ins[2], y=y, w=w.transpose(3, 0, 1, 2), b=const(ins[3])))   # -> in, out, h, w
        elif kind in ('ADD', 'MUL'):
            o = opts(tflite.AddOptions() if kind == 'ADD' else tflite.MulOptions())
            assert relu[o.FusedActivationFunction()] is False
            out.append(dict(kind=kind.lower(), x=ins[0], y=y, other=ins[1], value=const(ins[1])))
        elif kind == 'RESHAPE':
            out.append(dict(kind='reshape', x=ins[0], y=y, shape=shape(y)))
        elif kind == 'TRANSPOSE':
            out.append(dict(kind='transpose', x=ins[0], y=y, perm=const(ins[1]).tolist()))
        elif kind == 'SOFTMAX':
            assert opts(tflite.SoftmaxOptions()).Beta() == 1
            out.append(dict(kind='softmax', x=ins[0], y=y))                           # over the last axis
        elif kind == 'SUM':
            assert opts(tflite.ReducerOptions()).KeepDims()
            out.append(dict(kind='sum', x=ins[0], y=y, axes=np.atleast_1d(const(ins[1])).tolist()))
        elif kind in ('RESIZE_BILINEAR', 'RESIZE_NEAREST_NEIGHBOR'):
            o = opts(tflite.ResizeBilinearOptions() if kind == 'RESIZE_BILINEAR' else tflite.ResizeNearestNeighborOptions())
            assert o.HalfPixelCenters() and not o.AlignCorners()
            times = shape(y)[1] // shape(ins[0])[1]
            assert shape(y)[1] == shape(ins[0])[1] * times and shape(y)[2] == shape(ins[0])[2] * times
            out.append(dict(kind='smooth' if kind == 'RESIZE_BILINEAR' else 'nearest', x=ins[0], y=y, times=times))
        else:
            raise ValueError(kind)
    assert shape(g.Inputs(0)) == [1, SIDE, SIDE, 3] and shape(g.Outputs(0)) == [1, SIDE, SIDE, CLASSES]
    return out, g.Inputs(0), g.Outputs(0)


def onnx_model(path):
    """picture (1,256,256,3), -1...1 -> chance (1,256,256,6), 0...1 and adding up to 1 in every place"""
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    ls, first, last = layers(path)
    nodes, inits = [], []
    name = lambda i: f't{i}'

    def c(arr, tag):
        inits.append(numpy_helper.from_array(np.asarray(arr), tag))
        return tag

    def turned(n, x, make):
        """a layer that wants channels first, between two turns"""
        nodes.append(helper.make_node('Transpose', [x], [f'in{n}'], perm=[0, 3, 1, 2]))
        make(f'in{n}', f'out{n}')
        return f'out{n}', [0, 2, 3, 1]

    for n, l in enumerate(ls):
        k, x, y = l['kind'], name(l['x']), name(l['y'])
        if k == 'conv':
            top, left, bottom, right = l['pad']
            mid = f'pre{n}' if l['relu'] else None
            got, back = turned(n, x, lambda a, b: nodes.append(helper.make_node(
                'Conv', [a, c(l['w'], f'w{n}'), c(l['b'], f'b{n}')], [b], strides=[l['stride']] * 2, pads=[top, left, bottom, right], group=l['groups'])))
            nodes.append(helper.make_node('Transpose', [got], [mid or y], perm=back))
            if mid:
                nodes.append(helper.make_node('Relu', [mid], [y]))
        elif k == 'deconv':
            got, back = turned(n, x, lambda a, b: nodes.append(helper.make_node('ConvTranspose', [a, c(l['w'], f'w{n}'), c(l['b'], f'b{n}')], [b], strides=[2, 2])))
            nodes.append(helper.make_node('Transpose', [got], [y], perm=back))
        elif k in ('add', 'mul'):
            other = c(l['value'], f'v{n}') if l['value'] is not None else name(l['other'])
            nodes.append(helper.make_node('Add' if k == 'add' else 'Mul', [x, other], [y]))
        elif k == 'reshape':
            nodes.append(helper.make_node('Reshape', [x, c(np.int64(l['shape']), f's{n}')], [y]))
        elif k == 'transpose':
            nodes.append(helper.make_node('Transpose', [x], [y], perm=l['perm']))
        elif k == 'softmax':
            nodes.append(helper.make_node('Softmax', [x], [y], axis=-1))
        elif k == 'sum':
            nodes.append(helper.make_node('ReduceSum', [x, c(np.int64(l['axes']), f'a{n}')], [y], keepdims=1))
        elif k in ('smooth', 'nearest'):
            scales = c(np.float32([1, 1, l['times'], l['times']]), f'k{n}')
            how = dict(mode='linear', coordinate_transformation_mode='half_pixel') if k == 'smooth' else \
                dict(mode='nearest', coordinate_transformation_mode='asymmetric', nearest_mode='floor')
            got, back = turned(n, x, lambda a, b: nodes.append(helper.make_node('Resize', [a, '', scales], [b], **how)))
            nodes.append(helper.make_node('Transpose', [got], [y], perm=back))
    nodes.append(helper.make_node('Softmax', [name(last)], ['chance'], axis=-1))
    graph = helper.make_graph(nodes, 'people', [helper.make_tensor_value_info(name(first), TensorProto.FLOAT, [1, SIDE, SIDE, 3])],
                              [helper.make_tensor_value_info('chance', TensorProto.FLOAT, [1, SIDE, SIDE, CLASSES])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


class Net:
    """The ONNX copy, ready to run on pictures."""

    def __init__(self, path):
        import onnxruntime
        self.run = onnxruntime.InferenceSession(onnx_model(path).SerializeToString(), providers=['CPUExecutionProvider'])
        self.input = self.run.get_inputs()[0].name

    def __call__(self, rgb):
        """rgb: (256,256,3) 0...255 -> chance (256,256,6) 0...1"""
        return self.run.run(['chance'], {self.input: (rgb.astype(np.float32) / 127.5 - 1)[None]})[0][0]


def coreml_model(path, save_to):
    """image (256x256 colour picture) -> clothes and skin (256x256 grey pictures, white = there). Saved as an .mlpackage folder."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    ls, first, last = layers(path)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, SIDE, SIDE))], opset_version=ct.target.iOS17)
    def prog(image):
        t = {first: mb.transpose(x=image, perm=[0, 2, 3, 1], name='rows')}           # the picture comes channels first
        first_in = lambda x, n: mb.transpose(x=x, perm=[0, 3, 1, 2], name=f'in{n}')
        last_in = lambda x, n: mb.transpose(x=x, perm=[0, 2, 3, 1], name=f'out{n}')
        for n, l in enumerate(ls):
            k, x, y = l['kind'], t[l['x']], l['y']
            if k == 'conv':
                top, left, bottom, right = l['pad']
                v = mb.conv(x=first_in(x, n), weight=l['w'], bias=l['b'], strides=[l['stride']] * 2, pad_type='custom', pad=[top, bottom, left, right],
                            groups=l['groups'], name=f'conv{n}')
                v = last_in(v, n)
                t[y] = mb.relu(x=v, name=f'relu{n}') if l['relu'] else v
            elif k == 'deconv':
                t[y] = last_in(mb.conv_transpose(x=first_in(x, n), weight=l['w'], bias=l['b'], strides=[2, 2], pad_type='valid', name=f'deconv{n}'), n)
            elif k in ('add', 'mul'):
                other = l['value'] if l['value'] is not None else t[l['other']]
                t[y] = (mb.add if k == 'add' else mb.mul)(x=x, y=other, name=f'{k}{n}')
            elif k == 'reshape':
                t[y] = mb.reshape(x=x, shape=l['shape'], name=f'reshape{n}')
            elif k == 'transpose':
                t[y] = mb.transpose(x=x, perm=l['perm'], name=f'turn{n}')
            elif k == 'softmax':
                t[y] = mb.softmax(x=x, axis=-1, name=f'softmax{n}')
            elif k == 'sum':
                t[y] = mb.reduce_sum(x=x, axes=l['axes'], keep_dims=True, name=f'sum{n}')
            elif k == 'smooth':
                t[y] = last_in(mb.upsample_bilinear(x=first_in(x, n), scale_factor_height=float(l['times']), scale_factor_width=float(l['times']),
                                                    align_corners=False, name=f'smooth{n}'), n)
            elif k == 'nearest':
                t[y] = last_in(mb.upsample_nearest_neighbor(x=first_in(x, n), scale_factor_height=float(l['times']), scale_factor_width=float(l['times']),
                                                            name=f'nearest{n}'), n)
        chance = mb.transpose(x=mb.softmax(x=t[last], axis=-1, name='chance'), perm=[0, 3, 1, 2], name='classes')     # -> 1, 6, 256, 256
        one = lambda k, tag: mb.slice_by_size(x=chance, begin=[0, k, 0, 0], size=[1, 1, SIDE, SIDE], name=tag)
        clothes = mb.mul(x=one(CLOTHES, 'c'), y=255.0, name='clothes')
        skin = mb.mul(x=mb.add(x=one(SKIN[0], 'body'), y=one(SKIN[1], 'face'), name='bare'), y=255.0, name='skin')
        return clothes, skin

    prog.functions['main'].set_output_types([ct.ImageType(name='clothes', color_layout=ct.colorlayout.GRAYSCALE),
                                             ct.ImageType(name='skin', color_layout=ct.colorlayout.GRAYSCALE)])
    model = ct.convert(prog, source='milinternal', convert_to='mlprogram', minimum_deployment_target=ct.target.iOS17, compute_precision=ct.precision.FLOAT16,
                       inputs=[ct.ImageType(name='image', shape=(1, 3, SIDE, SIDE), scale=1 / 127.5, bias=[-1, -1, -1], color_layout=ct.colorlayout.RGB)])
    model.short_description = 'Says what in a picture of a person is clothes and what is skin. MediaPipe selfie multiclass model (Apache License 2.0), converted for Core ML.'
    model.author = 'Google (MediaPipe); converted for KiguCam'
    model.license = 'Apache License 2.0'
    model.input_description['image'] = 'A picture of people, squeezed to 256x256'
    model.output_description['clothes'] = 'White where there are clothes'
    model.output_description['skin'] = 'White where there is bare skin, of the face or the body'
    model.save(save_to)
    return model


def squeezed(photo):
    import cv2
    rgb = cv2.cvtColor(cv2.imread(photo), cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def reference(net, photo, save_to, side=64):
    """What the model makes of a photo, for the Mac check to hold the Core ML copy to: clothes, then skin, each on a
    grid of side x side, one byte a cell (the middle of each cell)."""
    chance = net(squeezed(photo))
    at = (2 * np.arange(side) + 1) * SIDE // (2 * side)
    maps = [chance[..., CLOTHES], chance[..., SKIN[0]] + chance[..., SKIN[1]]]
    np.concatenate([(m[at][:, at] * 255 + .5).astype(np.uint8).reshape(-1) for m in maps]).tofile(save_to)


def mediapipe_says(path, rgb):
    """MediaPipe's own runner on a 256x256 picture -> (256,256,6)"""
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=mpt.BaseOptions(model_asset_path=path), output_confidence_masks=True, output_category_mask=False))
    res = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    return np.stack([np.squeeze(m.numpy_view()) for m in res.confidence_masks], -1).astype(np.float32)


if __name__ == '__main__':
    import sys
    model, save_to, photo, answer = sys.argv[1:5]
    net = Net(model)
    rgb = squeezed(photo)
    mine, theirs = net(rgb), mediapipe_says(model, rgb)
    print('the ONNX copy against MediaPipe\'s runner on %s: largest difference %.4f, places with another class on top: %d of %d'
          % (photo, np.abs(mine - theirs).max(), int((mine.argmax(-1) != theirs.argmax(-1)).sum()), SIDE * SIDE))
    reference(net, photo, answer)
    coreml_model(model, save_to)
    print('saved', save_to, 'and', answer)
