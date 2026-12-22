"""Makes Models/Hair.mlpackage, the model the app finds hair with, from MediaPipe's hair model.

    pip install tflite onnx onnxruntime coremltools opencv-python numpy
    curl -LO https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/latest/hair_segmenter.tflite
    python3 Tools/hairmodel/make.py hair_segmenter.tflite Models/Hair.mlpackage KiguCamTests/Photos/long.jpg KiguCamTests/Photos/long-hair.bin

The model (Apache License 2.0) is a TFLite file with three layer kinds only MediaPipe's own runner knows, so it is
read into a plain list of layers and rebuilt twice: as ONNX, which runs anywhere and was compared with MediaPipe's
runner (the same answer to the pixel on the test photos), and as Core ML for the app. The ONNX copy also writes the
answer the Mac check (Tools/maccheck) holds the Core ML copy to.

Layout: TFLite is height-width-channels, ONNX and Core ML are channels-height-width; `layers()` hands out
weights already turned for the second.
"""
import numpy as np
import tflite

PAD = {0: 'SAME', 1: 'VALID'}


def layers(path):
    buf = open(path, 'rb').read()
    m = tflite.Model.GetRootAsModel(buf, 0)
    g = m.Subgraphs(0)
    names = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith('_')}

    def const(i):
        t = g.Tensors(i)
        raw = m.Buffers(t.Buffer()).DataAsNumpy()
        assert t.Type() == tflite.TensorType.FLOAT32
        return np.frombuffer(raw.tobytes(), np.float32).reshape([t.Shape(j) for j in range(t.ShapeLength())]).copy()

    out = []
    for n in range(g.OperatorsLength()):
        op = g.Operators(n)
        code = m.OperatorCodes(op.OpcodeIndex())
        kind = names[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
        ins = [op.Inputs(j) for j in range(op.InputsLength())]
        outs = [op.Outputs(j) for j in range(op.OutputsLength())]
        if kind in ('CONV_2D', 'DEPTHWISE_CONV_2D'):
            o = tflite.Conv2DOptions() if kind == 'CONV_2D' else tflite.DepthwiseConv2DOptions()
            o.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            assert o.FusedActivationFunction() == 0 and o.StrideH() == o.StrideW() and o.DilationHFactor() == o.DilationWFactor()
            w = const(ins[1])
            deep = kind == 'DEPTHWISE_CONV_2D'
            w = w.transpose(3, 0, 1, 2) if deep else w.transpose(0, 3, 1, 2)          # -> out, in/groups, h, w
            k, s, d = w.shape[2], o.StrideH(), o.DilationHFactor()
            if PAD[o.Padding()] == 'SAME':
                assert s == 1 and k % 2 == 1                                           # the only kind this model uses
                pad = d * (k - 1) // 2
            else:
                pad = 0
            out.append(dict(kind='conv', x=ins[0], y=outs[0], w=w, b=const(ins[2]), stride=s, dilation=d, pad=pad, groups=w.shape[0] if deep else 1))
        elif kind == 'PRELU':
            out.append(dict(kind='prelu', x=ins[0], y=outs[0], slope=const(ins[1]).reshape(-1)))
        elif kind == 'ADD':
            o = tflite.AddOptions()
            o.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            assert o.FusedActivationFunction() == 0
            out.append(dict(kind='add', x=ins, y=outs[0]))
        elif kind == 'CONCATENATION':
            out.append(dict(kind='concat', x=ins, y=outs[0]))
        elif kind == 'CUSTOM':
            name = code.CustomCode().decode()
            opts = np.frombuffer(op.CustomOptionsAsNumpy().tobytes(), np.int32).tolist()
            if name == 'MaxPoolingWithArgmax2D':
                assert opts[1:5] == [2, 2, 2, 2]                                       # 2x2 windows, step 2
                out.append(dict(kind='pool', x=ins[0], y=outs[0], where=outs[1]))
            elif name == 'MaxUnpooling2D':
                assert opts[1:5] == [2, 2, 2, 2]
                out.append(dict(kind='unpool', x=ins[0], where=ins[1], y=outs[0]))
            elif name == 'Convolution2DTransposeBias':
                assert opts == [1, 2, 2]                                               # SAME, step 2
                w = const(ins[1]).transpose(3, 0, 1, 2)                                # -> in, out, h, w
                out.append(dict(kind='deconv', x=ins[0], y=outs[0], w=w, b=const(ins[2]), crop=w.shape[2] - 2))   # 3x3: one row and column cut at the far end
            else:
                raise ValueError(name)
        else:
            raise ValueError(kind)
    return out, g.Inputs(0), g.Outputs(0)


def onnx_model(path):
    """rgba (1,4,512,512), 0...1 -> hair (1,1,512,512), 0...1"""
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    ls, first, last = layers(path)
    nodes, inits, pooled = [], [], {}
    name = lambda i: f't{i}'

    def c(arr, tag):
        inits.append(numpy_helper.from_array(np.asarray(arr), tag))
        return tag

    for n, l in enumerate(ls):
        k = l['kind']
        if k == 'conv':
            nodes.append(helper.make_node('Conv', [name(l['x']), c(l['w'], f'w{n}'), c(l['b'], f'b{n}')], [name(l['y'])], strides=[l['stride']] * 2,
                                          dilations=[l['dilation']] * 2, pads=[l['pad']] * 4, group=l['groups']))
        elif k == 'prelu':
            nodes.append(helper.make_node('PRelu', [name(l['x']), c(l['slope'].reshape(-1, 1, 1), f's{n}')], [name(l['y'])]))
        elif k == 'add':
            nodes.append(helper.make_node('Add', [name(i) for i in l['x']], [name(l['y'])]))
        elif k == 'concat':
            nodes.append(helper.make_node('Concat', [name(i) for i in l['x']], [name(l['y'])], axis=1))
        elif k == 'pool':
            nodes.append(helper.make_node('MaxPool', [name(l['x'])], [name(l['y'])], kernel_shape=[2, 2], strides=[2, 2]))
            pooled[l['where']] = (l['x'], l['y'])
        elif k == 'unpool':                                                            # the value goes back to where the largest one was
            before, after = pooled[l['where']]
            scales = c(np.float32([1, 1, 2, 2]), f'k{n}')
            nodes.append(helper.make_node('Resize', [name(after), '', scales], [f'u{n}'], mode='nearest'))
            nodes.append(helper.make_node('Equal', [name(before), f'u{n}'], [f'e{n}']))
            nodes.append(helper.make_node('Cast', [f'e{n}'], [f'm{n}'], to=TensorProto.FLOAT))
            nodes.append(helper.make_node('Resize', [name(l['x']), '', scales], [f'v{n}'], mode='nearest'))
            nodes.append(helper.make_node('Mul', [f'v{n}', f'm{n}'], [name(l['y'])]))
        elif k == 'deconv':
            nodes.append(helper.make_node('ConvTranspose', [name(l['x']), c(l['w'], f'w{n}'), c(l['b'], f'b{n}')], [name(l['y'])], strides=[2, 2],
                                          pads=[0, 0, l['crop'], l['crop']]))
    two = c(np.int64([0, 1]), 'split')
    nodes.append(helper.make_node('Split', [name(last), ], ['back', 'front'], axis=1, num_outputs=2))
    nodes.append(helper.make_node('Sub', ['front', 'back'], ['gap']))
    nodes.append(helper.make_node('Sigmoid', ['gap'], ['hair']))                       # softmax over two = sigmoid of the gap
    graph = helper.make_graph(nodes, 'hair', [helper.make_tensor_value_info(name(first), TensorProto.FLOAT, [1, 4, 512, 512])],
                              [helper.make_tensor_value_info('hair', TensorProto.FLOAT, [1, 1, 512, 512]),
                               helper.make_tensor_value_info(name(last), TensorProto.FLOAT, [1, 2, 512, 512])], inits[:-1])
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

    def __call__(self, rgb, before=None):
        """rgb: (512,512,3) 0...1, before: (512,512) 0...1 or None -> hair (512,512) 0...1"""
        x = np.zeros((1, 4, 512, 512), np.float32)
        x[0, :3] = rgb.transpose(2, 0, 1)
        if before is not None:
            x[0, 3] = before
        return self.run.run(['hair'], {self.input: x})[0][0, 0]


def coreml_model(path, save_to):
    """image (512x512 colour picture) -> hair (512x512 grey picture, white = hair). Saved as an .mlpackage folder."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    ls, first, last = layers(path)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, 512, 512))], opset_version=ct.target.iOS17)
    def prog(image):
        t, pooled = {first: image}, {}
        for n, l in enumerate(ls):
            k, y = l['kind'], l['y']
            if k == 'conv':
                # The model's fourth input is "the hair found one frame earlier". MediaPipe's own runner leaves it
                # empty, and feeding the answer back made it find less, so it is left out and its weights with it.
                w = l['w'][:, :3] if l['x'] == first else l['w']
                t[y] = mb.conv(x=t[l['x']], weight=w, bias=l['b'], strides=[l['stride']] * 2, dilations=[l['dilation']] * 2,
                               pad_type='custom', pad=[l['pad']] * 4, groups=l['groups'], name=f'conv{n}')
            elif k == 'prelu':
                t[y] = mb.prelu(x=t[l['x']], alpha=l['slope'], name=f'prelu{n}')
            elif k == 'add':
                t[y] = mb.add(x=t[l['x'][0]], y=t[l['x'][1]], name=f'add{n}')
            elif k == 'concat':
                t[y] = mb.concat(values=[t[i] for i in l['x']], axis=1, name=f'concat{n}')
            elif k == 'pool':
                t[y] = mb.max_pool(x=t[l['x']], kernel_sizes=[2, 2], strides=[2, 2], pad_type='valid', name=f'pool{n}')
                pooled[l['where']] = (l['x'], y)
            elif k == 'unpool':                                                        # Core ML has no unpooling: the value goes back to where the largest one was
                before, after = pooled[l['where']]
                up = lambda x, tag: mb.upsample_nearest_neighbor(x=x, scale_factor_height=2.0, scale_factor_width=2.0, name=f'{tag}{n}')
                spot = mb.cast(x=mb.equal(x=t[before], y=up(t[after], 'top'), name=f'same{n}'), dtype='fp32', name=f'spot{n}')
                t[y] = mb.mul(x=up(t[l['x']], 'up'), y=spot, name=f'unpool{n}')
            elif k == 'deconv':
                w, b = l['w'], l['b']
                if y == last:                                                          # two scores (not hair, hair): only their gap matters
                    w, b = w[:, 1:2] - w[:, 0:1], b[1:2] - b[0:1]
                t[y] = mb.conv_transpose(x=t[l['x']], weight=w, bias=b, strides=[2, 2], pad_type='custom', pad=[0, l['crop'], 0, l['crop']], name=f'deconv{n}')
        return mb.mul(x=mb.sigmoid(x=t[last], name='chance'), y=255.0, name='hair')

    prog.functions['main'].set_output_types([ct.ImageType(name='hair', color_layout=ct.colorlayout.GRAYSCALE)])
    model = ct.convert(prog, source='milinternal', convert_to='mlprogram', minimum_deployment_target=ct.target.iOS17, compute_precision=ct.precision.FLOAT16,
                       inputs=[ct.ImageType(name='image', shape=(1, 3, 512, 512), scale=1 / 255.0, color_layout=ct.colorlayout.RGB)])
    model.short_description = 'Finds hair in a picture of a person. MediaPipe hair segmentation model (Apache License 2.0), converted for Core ML.'
    model.author = 'Google (MediaPipe); converted for KiguCam'
    model.license = 'Apache License 2.0'
    model.input_description['image'] = 'A picture of people, squeezed to 512x512'
    model.output_description['hair'] = 'White where there is hair'
    model.save(save_to)
    return model


def reference(model, photo, save_to, side=128):
    """What the model says about a photo, on a side x side grid of bytes read the way the app reads it."""
    import cv2
    net = Net(model)
    rgb = cv2.cvtColor(cv2.imread(photo), cv2.COLOR_BGR2RGB)
    hair = net(cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255)
    at = ((2 * np.arange(side) + 1) * 512) // (2 * side)
    (hair[at][:, at] * 255 + .5).astype(np.uint8).tofile(save_to)


if __name__ == '__main__':
    import shutil, sys
    shutil.rmtree(sys.argv[2], ignore_errors=True)
    print(coreml_model(sys.argv[1], sys.argv[2]).get_spec().description)
    if len(sys.argv) > 4:
        reference(sys.argv[1], sys.argv[3], sys.argv[4])
