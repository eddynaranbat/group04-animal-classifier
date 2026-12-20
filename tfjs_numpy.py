"""Lightweight Python inference for the user's Teachable Machine TFJS image export.

Loads the exact floating-point weights stored in `model.json` + `weights.bin`.
Supports this export's MobileNetV2 (Conv2D, DepthwiseConv2D, BatchNorm,
ReLU6, Add, padding, global average pooling, dense softmax) with NumPy/SciPy.
Unlike TensorFlow SavedModel readers, it can open the ORIGINAL TFJS export.

This is inference only. The network was trained in Google Teachable Machine.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.signal import correlate2d

IMAGE_SIZE = (224, 224)


def load_tfjs_export(folder: str | Path):
    """Return the trained model, labels and its metadata; checks supported architecture."""
    root = Path(folder)
    topology = json.loads((root / 'model.json').read_text('utf-8'))
    metadata = json.loads((root / 'metadata.json').read_text('utf-8'))
    labels = metadata.get('labels', [])
    if len(labels) != 3 or [lab.lower() for lab in labels] != ['cat', 'dog', 'bird']:
        raise ValueError(f'Expected Cat/Dog/Bird labels. Got {labels!r}.')
    manifests = topology['weightsManifest']
    weights = {}
    for group in manifests:
        blob = b''.join((root / p).read_bytes() for p in group['paths'])
        offset = 0
        for spec in group['weights']:
            if spec['dtype'] != 'float32':
                raise ValueError(f"Unsupported weight dtype: {spec['dtype']}")
            count = int(np.prod(spec['shape']))
            bytecount = count * 4
            if offset + bytecount > len(blob):
                raise ValueError('Truncated weights.bin; re-export the model.')
            weights[spec['name']] = np.frombuffer(blob[offset:offset+bytecount], dtype='<f4').copy().reshape(spec['shape'])
            offset += bytecount
        if offset != len(blob):
            raise ValueError(f'Weight count mismatch: {len(blob)-offset} trailing bytes.')
    root_cfg = topology['modelTopology']['config']['layers']
    encoder = root_cfg[0]['config']['layers'][0]['config']['layers']
    dense = root_cfg[1]['config']['layers']
    kinds = {ly['class_name'] for ly in encoder + dense}
    supported = {'InputLayer','ZeroPadding2D','Conv2D','DepthwiseConv2D',
                 'BatchNormalization','ReLU','Add','Dense'}
    if kinds - supported:
        raise ValueError(f'Unrecognized model layers: {sorted(kinds-supported)}')
    if metadata.get('imageSize') != 224:
        raise ValueError(f"Unsupported image size: {metadata.get('imageSize')}")
    return TFJSImageModel(encoder, dense, weights), labels, metadata


def preprocess(image: Image.Image) -> np.ndarray:
    """RGB, square centre crop, resize to 224, and normalize to [-1, +1]."""
    rgb = ImageOps.exif_transpose(image).convert('RGB')
    fitted = ImageOps.fit(rgb, IMAGE_SIZE, method=Image.Resampling.BILINEAR)
    return np.asarray(fitted, dtype=np.float32) / np.float32(127.5) - np.float32(1.)


def _pad_same(x, kh, kw, stride_h, stride_w):
    h,w = x.shape[:2]
    oh = int(np.ceil(h/stride_h))
    ow = int(np.ceil(w/stride_w))
    ph = max(0, (oh-1)*stride_h + kh - h)
    pw = max(0, (ow-1)*stride_w + kw - w)
    return np.pad(x, ((ph//2, ph-ph//2), (pw//2, pw-pw//2), (0,0)),mode='constant')


def _conv(x, kernel, strides, padding, *, depthwise=False):
    kh,kw = kernel.shape[:2]
    sh,sw = strides
    if padding == 'same':
        x = _pad_same(x,kh,kw,sh,sw)
    elif padding != 'valid':
        raise ValueError(f'Padding type {padding!r} is not supported')
    if kh == kw == 1 and not depthwise:
        return np.asarray(x[::sh,::sw].reshape(-1,x.shape[-1]) @ kernel[0,0], dtype=np.float32).reshape(
            len(x[::sh]),len(x[::sw]),kernel.shape[-1])
    oh = (x.shape[0]-kh)//sh + 1
    ow = (x.shape[1]-kw)//sw + 1
    if depthwise:
        c, mult = kernel.shape[2:]
        if c != x.shape[-1]:
            raise ValueError('Depthwise input channels do not match weights')
        result = np.empty((oh,ow,c*mult),dtype=np.float32)
        for i in range(c):
            for d in range(mult):
                r = correlate2d(x[:,:,i],kernel[:,:,i,d], mode='valid')
                result[:,:,i*mult+d] = r[::sh,::sw]
        return result
    c_in,c_out = kernel.shape[2:]
    if c_in != x.shape[-1]:
        raise ValueError('Conv input channels do not match weights')
    result = np.zeros((oh,ow,c_out), dtype=np.float32)
    for ci in range(c_in):
        for co in range(c_out):
            result[:,:,co] += correlate2d(x[:,:,ci],kernel[:,:,ci,co],mode='valid')[::sh,::sw]
    return result


class TFJSImageModel:
    def __init__(self, encoder, dense, weights):
        self.encoder = encoder
        self.dense = dense
        self.weights = weights

    def predict(self, image: Image.Image) -> np.ndarray:
        """Return 3 probabilities in model label order, using the saved trained weights."""
        w = self.weights
        activations = {}
        cur = preprocess(image)
        for layer in self.encoder:
            kind = layer['class_name']
            cfg = layer['config']
            name = cfg['name']
            if kind == 'InputLayer':
                activations[name] = cur
                continue
            sources = layer.get('inbound_nodes',[])
            if sources:
                inputs = [activations[item[0]] for item in sources[0]]
                cur = inputs[0]
            else:
                inputs = [cur]
            if kind == 'ZeroPadding2D':
                p = cfg['padding']
                cur = np.pad(cur, (tuple(p[0]),tuple(p[1]),(0,0)))
            elif kind in ('Conv2D','DepthwiseConv2D'):
                key = f'{name}/depthwise_kernel' if kind == 'DepthwiseConv2D' else f'{name}/kernel'
                cur = _conv(cur, w[key], cfg['strides'], cfg['padding'], depthwise=kind=='DepthwiseConv2D')
                if cfg.get('use_bias'):
                    cur = cur + w[f'{name}/bias']
            elif kind == 'BatchNormalization':
                gamma = w.get(f'{name}/gamma', 1.)
                beta = w.get(f'{name}/beta', 0.)
                mean = w[f'{name}/moving_mean']
                var = w[f'{name}/moving_variance']
                cur = (cur - mean) * (gamma / np.sqrt(var + np.float32(cfg['epsilon']))) + beta
            elif kind == 'ReLU':
                cur = np.maximum(cur, np.float32(0.))
                if cfg.get('max_value') is not None:
                    cur = np.minimum(cur, np.float32(cfg['max_value']))
            elif kind == 'Add':
                cur = sum(inputs)
            else:
                raise ValueError(f'Unsupported layer: {kind}')
            activations[name] = np.asarray(cur,dtype=np.float32)
        # Teachable Machine MobileNetV2: global average pool of last feature map.
        cur = activations[self.encoder[-1]['config']['name']].mean(axis=(0,1))
        for layer in self.dense:
            cfg = layer['config']
            name = cfg['name']
            cur = cur @ w[f'{name}/kernel']
            if cfg.get('use_bias'):
                cur = cur + w[f'{name}/bias']
            activation = cfg['activation']
            if activation == 'relu':
                cur = np.maximum(cur,0.)
            elif activation == 'softmax':
                shifted = cur - np.max(cur)
                exp = np.exp(shifted)
                cur = exp / np.sum(exp)
            elif activation != 'linear':
                raise ValueError(f'Unsupported dense activation: {activation}')
        scores = np.asarray(cur,dtype=np.float64)
        if scores.shape != (3,) or not np.all(np.isfinite(scores)):
            raise ValueError('Invalid output from trained model')
        if scores.sum() <= 0:
            raise ValueError('Invalid zero probabilities')
        return (scores/scores.sum()).astype(float)
