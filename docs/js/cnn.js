// Plain JavaScript forward pass of BetterCNN (no dependencies).
// Layout follows PyTorch: activations are [channels][height][width] in a flat Float32Array.

export function loadWeights(manifest, buffer) {
  const all = new Float32Array(buffer);
  if (all.length !== manifest.total_floats) {
    throw new Error(`weights.bin has ${all.length} floats, expected ${manifest.total_floats}`);
  }
  const w = {};
  for (const t of manifest.tensors) {
    w[t.name] = { data: all.subarray(t.offset, t.offset + t.length), shape: t.shape };
  }
  return w;
}

// 3x3 convolution, stride 1, zero padding 1, followed by ReLU.
function conv3x3Relu(input, cin, size, weight, bias) {
  const cout = bias.length;
  const hw = size * size;
  const out = new Float32Array(cout * hw);
  for (let o = 0; o < cout; o++) {
    const acc = out.subarray(o * hw, (o + 1) * hw);
    acc.fill(bias[o]);
    for (let i = 0; i < cin; i++) {
      const src = input.subarray(i * hw, (i + 1) * hw);
      const k = (o * cin + i) * 9;
      for (let ky = 0; ky < 3; ky++) {
        for (let kx = 0; kx < 3; kx++) {
          const wv = weight[k + ky * 3 + kx];
          const dy = ky - 1, dx = kx - 1;
          const y0 = Math.max(0, -dy), y1 = Math.min(size, size - dy);
          const x0 = Math.max(0, -dx), x1 = Math.min(size, size - dx);
          for (let y = y0; y < y1; y++) {
            const row = y * size, srow = (y + dy) * size + dx;
            for (let x = x0; x < x1; x++) acc[row + x] += wv * src[srow + x];
          }
        }
      }
    }
    for (let p = 0; p < hw; p++) if (acc[p] < 0) acc[p] = 0;
  }
  return out;
}

function maxPool2(input, channels, size) {
  const half = size / 2;
  const out = new Float32Array(channels * half * half);
  for (let c = 0; c < channels; c++) {
    for (let y = 0; y < half; y++) {
      for (let x = 0; x < half; x++) {
        const b = c * size * size + 2 * y * size + 2 * x;
        out[c * half * half + y * half + x] = Math.max(
          input[b], input[b + 1], input[b + size], input[b + size + 1]);
      }
    }
  }
  return out;
}

function linear(input, weight, bias, relu) {
  const n = bias.length, m = input.length;
  const out = new Float32Array(n);
  for (let j = 0; j < n; j++) {
    let s = bias[j];
    const row = j * m;
    for (let i = 0; i < m; i++) s += weight[row + i] * input[i];
    out[j] = relu && s < 0 ? 0 : s;
  }
  return out;
}

export function softmax(logits) {
  const max = Math.max(...logits);
  const exps = Array.from(logits, (v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

// rgba: Uint8ClampedArray/Uint8Array of a 32x32 RGBA image (as from canvas getImageData).
export function preprocess(rgba, mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5]) {
  const x = new Float32Array(3 * 32 * 32);
  for (let p = 0; p < 1024; p++) {
    for (let c = 0; c < 3; c++) x[c * 1024 + p] = (rgba[p * 4 + c] / 255 - mean[c]) / std[c];
  }
  return x;
}

export function forward(w, x) {
  let h = conv3x3Relu(x, 3, 32, w['conv1.weight'].data, w['conv1.bias'].data);
  h = conv3x3Relu(h, 32, 32, w['conv2.weight'].data, w['conv2.bias'].data);
  h = maxPool2(h, 32, 32);
  h = conv3x3Relu(h, 32, 16, w['conv3.weight'].data, w['conv3.bias'].data);
  h = conv3x3Relu(h, 64, 16, w['conv4.weight'].data, w['conv4.bias'].data);
  h = maxPool2(h, 64, 16);
  h = linear(h, w['fc1.weight'].data, w['fc1.bias'].data, true); // dropout is a no-op at inference
  const logits = linear(h, w['fc2.weight'].data, w['fc2.bias'].data, false);
  return softmax(logits);
}
