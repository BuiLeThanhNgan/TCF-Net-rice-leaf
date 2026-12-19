"""Xuất ONNX các mô hình của đồ án để đo độ trễ (trọng số không ảnh hưởng thời gian chạy)."""
import sys, time, torch, torch.nn as nn, timm, numpy as np, onnxruntime as ort
from pathlib import Path
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "models"); OUT.mkdir(parents=True, exist_ok=True)
IMG, HAND_DIM, NC = 224, 1906, 4

class TCFNet(nn.Module):      # chép từ notebook chính
    def __init__(self, tid, hand_dim=HAND_DIM, hid=256):
        super().__init__()
        self.cnn = timm.create_model(tid, pretrained=False, num_classes=0); self.cnn.eval()
        with torch.no_grad(): d = self.cnn(torch.zeros(2, 3, IMG, IMG)).shape[1]
        self.hand = nn.Sequential(nn.Linear(hand_dim, hid), nn.BatchNorm1d(hid), nn.ReLU(), nn.Dropout(0.3))
        self.gate = nn.Linear(d + hid, 2); self.drop = nn.Dropout(0.2); self.fc = nn.Linear(d + hid, NC)
    def forward(self, x, f):
        a, b = self.cnn(x), self.hand(f)
        w = torch.softmax(self.gate(torch.cat([a, b], 1)), 1) * 2
        return self.fc(self.drop(torch.cat([a * w[:, :1], b * w[:, 1:]], 1)))

MODELS = {
    "mnv4s":      ("MobileNetV4-S",      "mobilenetv4_conv_small.e2400_r224_in1k", False),
    "effvit_b0":  ("EfficientViT-B0",    "efficientvit_b0.r224_in1k",              False),
    "deit_tiny":  ("DeiT-Tiny",          "deit_tiny_patch16_224.fb_in1k",          False),
    "tinyvit_5m": ("TinyViT-5M",         "tiny_vit_5m_224.in1k",                   False),
    "tcf_mnv4":   ("TCF-MNv4-R (phần mạng)", "mobilenetv4_conv_small.e2400_r224_in1k", True),
}
torch.manual_seed(0); rows = []
for key, (name, tid, tcf) in MODELS.items():
    net = (TCFNet(tid) if tcf else timm.create_model(tid, pretrained=False, num_classes=NC)).eval()
    x = torch.randn(1, 3, IMG, IMG); f = torch.randn(1, HAND_DIM)
    args, names = ((x, f), ["x", "f"]) if tcf else ((x,), ["x"])
    fp = OUT / f"{key}.onnx"
    torch.onnx.export(net, args, str(fp), input_names=names, output_names=["y"], opset_version=17, dynamo=False)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    s = ort.InferenceSession(str(fp), so, providers=["CPUExecutionProvider"])
    feed = {"x": x.numpy()} | ({"f": f.numpy()} if tcf else {})
    with torch.no_grad(): ref = net(*args).numpy()
    out = s.run(None, feed)[0]
    for _ in range(5): s.run(None, feed)
    t = [];
    for _ in range(30):
        t0 = time.perf_counter(); s.run(None, feed); t.append((time.perf_counter() - t0) * 1000)
    rows.append((key, name, fp.stat().st_size / 1e6, float(np.median(t)), float(np.abs(out - ref).max())))
    print(f"{key:11s} {name:24s} {rows[-1][2]:6.1f} MB  ORT 1 luồng {rows[-1][3]:6.1f} ms  sai khác {rows[-1][4]:.1e}")
