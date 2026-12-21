"""Local CTC text recognition adapter with character-level evidence."""
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class OpenOCRRecognizer:
    def __init__(self, model, dictionary, *, output_kind='probabilities', max_width=1536):
        model, dictionary = Path(model), Path(dictionary)
        if not model.is_file() or not dictionary.is_file():
            raise FileNotFoundError('OpenOCR needs an existing ONNX model and dictionary')
        if output_kind not in ('probabilities', 'logits'):
            raise ValueError('CTC output must be probabilities or logits')
        self.tokens = [''] + dictionary.read_text(encoding='utf-8').splitlines() + [' ']
        self.output_kind = output_kind
        self.max_width = max_width
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1 or len(inputs[0].shape) != 4 or len(outputs[0].shape) != 3:
            raise ValueError('Expected one float32 NCHW input and one BTC CTC output')
        self.input = inputs[0]
        if self.input.type != 'tensor(float)' or self.input.shape[1] != 3:
            raise ValueError('Expected three-channel float32 model input')
        output_classes = outputs[0].shape[-1]
        if isinstance(output_classes, int) and output_classes != len(self.tokens):
            raise ValueError('CTC vocabulary does not match ONNX output')
        self.height = self.input.shape[2] if isinstance(self.input.shape[2], int) else 48
        self.width = self.input.shape[3] if isinstance(self.input.shape[3], int) else None
        self.batch = self.input.shape[0] if isinstance(self.input.shape[0], int) else None
        if self.batch not in (None, 1):
            raise ValueError('Fixed batch size other than one is unsupported')

    def _tensor(self, crop):
        if crop.ndim != 3 or crop.shape[2] != 3 or crop.size == 0:
            raise ValueError('Expected a nonempty BGR crop')
        required = max(1, int(np.ceil(self.height * crop.shape[1] / crop.shape[0])))
        width = self.width or min(self.max_width, max(320, required))
        used = min(width, required)
        tensor = np.zeros((3, self.height, width), dtype=np.float32)
        scaled = cv2.resize(crop, (used, self.height)).astype(np.float32) / 127.5 - 1
        tensor[:, :, :used] = scaled.transpose(2, 0, 1)
        return tensor

    def _decode(self, output):
        if output.ndim != 2 or output.shape[-1] != len(self.tokens) or not np.isfinite(output).all():
            raise ValueError('Invalid CTC output')
        if self.output_kind == 'logits':
            output = np.exp(output - output.max(axis=-1, keepdims=True))
            output /= output.sum(axis=-1, keepdims=True)
        elif output.min() < 0 or output.max() > 1 or not np.allclose(output.sum(axis=-1), 1, atol=0.02):
            raise ValueError('Expected normalized CTC probabilities')
        characters = []
        previous = 0
        for row in output:
            index = int(row.argmax())
            if index != 0:
                probability = float(row[index])
                if index != previous:
                    alternative_ids = np.argsort(row)[-3:][::-1]
                    characters.append({'text': self.tokens[index], 'confidence': probability,
                                       'alternatives': [{'text': self.tokens[int(i)], 'confidence': float(row[i])}
                                                        for i in alternative_ids if i != index and i != 0]})
                elif characters and probability > characters[-1]['confidence']:
                    characters[-1]['confidence'] = probability
            previous = index
        scores = [character['confidence'] for character in characters]
        return {'text': ''.join(c['text'] for c in characters), 'confidence': float(np.mean(scores)) if scores else 0.0,
                'minCharacterConfidence': min(scores, default=0.0), 'characters': characters}

    def recognize(self, crops):
        groups = defaultdict(list)
        for i, crop in enumerate(crops):
            tensor = self._tensor(crop)
            groups[tensor.shape].append((i, tensor))
        result = [None] * len(crops)
        for items in groups.values():
            batch_size = self.batch or 4
            for start in range(0, len(items), batch_size):
                batch = items[start:start + batch_size]
                output = self.session.run(None, {self.input.name: np.stack([tensor for _, tensor in batch])})[0]
                if output.ndim != 3 or output.shape[0] != len(batch):
                    raise ValueError('CTC model changed batch cardinality')
                for (index, _), probabilities in zip(batch, output):
                    result[index] = self._decode(probabilities)
        return result
