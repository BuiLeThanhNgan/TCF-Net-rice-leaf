// Bản JavaScript của đặc trưng thủ công TCF-Net (log → MCLBP 1650 + Correlogram 256), theo notebook chính.
// rgb: Uint8Array kích thước H*W*3 (RGB xen kẽ), H = W = 224.
function tcfFeatures(rgb, H, W) {
  const N = H * W, LOG = new Uint8Array(256), den = Math.log1p(255);
  for (let v = 0; v < 256; v++) LOG[v] = Math.floor(255 * Math.log1p(v) / den);
  const im = new Uint8Array(N * 3);
  for (let i = 0; i < N * 3; i++) im[i] = LOG[rgb[i]];
  const out = new Float32Array(1906); let o = 0;
  // điểm lấy mẫu của LBP P=8, R=1 (như skimage: làm tròn 5 chữ số, nội suy song tuyến, ngoài ảnh = 0)
  const P = 8, rp = [], cp = [];
  for (let p = 0; p < P; p++) {
    rp.push(Math.round(-Math.sin(2 * Math.PI * p / P) * 1e5) / 1e5);
    cp.push(Math.round(Math.cos(2 * Math.PI * p / P) * 1e5) / 1e5);
  }
  const lbp = new Uint8Array(N), ch = new Float64Array(N), tex = new Float64Array(P), s = new Uint8Array(P);
  const at = (r, c) => (r < 0 || c < 0 || r >= H || c >= W) ? 0 : ch[r * W + c];
  const bil = (r, c) => {
    // cùng thứ tự phép tính với skimage (_shared/interpolation.pxd) để vùng phẳng cho đúng mã LBP
    const r0 = Math.floor(r), c0 = Math.floor(c), r1 = Math.ceil(r), c1 = Math.ceil(c), dr = r - r0, dc = c - c0;
    const top = (1 - dc) * at(r0, c0) + dc * at(r0, c1), bot = (1 - dc) * at(r1, c0) + dc * at(r1, c1);
    return (1 - dr) * top + dr * bot;
  };
  for (let k = 0; k < 3; k++) {
    for (let i = 0; i < N; i++) ch[i] = im[i * 3 + k];
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
      const ctr = ch[r * W + c]; let sum = 0, changes = 0;
      for (let p = 0; p < P; p++) { tex[p] = bil(r + rp[p], c + cp[p]); s[p] = tex[p] - ctr >= 0 ? 1 : 0; sum += s[p]; }
      for (let p = 0; p < P - 1; p++) changes += s[p] !== s[p + 1] ? 1 : 0;
      lbp[r * W + c] = changes <= 2 ? sum : P + 1;
    }
    for (let L = 1; L <= 5; L++) {
      const ys = [], xs = [];
      for (let t = 0; t <= L; t++) { ys.push(Math.floor(H * t / L)); xs.push(Math.floor(W * t / L)); }
      for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) {
        const h = new Float64Array(P + 2); let n = 0;
        for (let r = ys[i]; r < ys[i + 1]; r++) for (let c = xs[j]; c < xs[j + 1]; c++) { h[lbp[r * W + c]]++; n++; }
        for (let b = 0; b < P + 2; b++) out[o++] = h[b] / Math.max(n, 1);
      }
    }
  }
  // Color Correlogram: 4 mức/kênh → 64 màu, khoảng cách 1, 3, 5, 7 (ngang + dọc)
  const idx = new Uint8Array(N);
  for (let i = 0; i < N; i++) idx[i] = (im[i * 3] >> 6) * 16 + (im[i * 3 + 1] >> 6) * 4 + (im[i * 3 + 2] >> 6);
  for (const d of [1, 3, 5, 7]) {
    const same = new Float64Array(64), tot = new Float64Array(64);
    for (let r = 0; r < H; r++) for (let c = 0; c + d < W; c++) { const a = idx[r * W + c]; tot[a]++; if (a === idx[r * W + c + d]) same[a]++; }
    for (let r = 0; r + d < H; r++) for (let c = 0; c < W; c++) { const a = idx[r * W + c]; tot[a]++; if (a === idx[(r + d) * W + c]) same[a]++; }
    for (let b = 0; b < 64; b++) out[o++] = same[b] / Math.max(tot[b], 1);
  }
  return out;
}
if (typeof module !== "undefined") module.exports = { tcfFeatures };
