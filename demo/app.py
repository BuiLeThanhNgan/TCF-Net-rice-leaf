"""Demo nhận dạng bệnh lá lúa trên ảnh suy giảm, chạy trên CPU laptop (không cần Kaggle, không cần mạng).

Chạy:  python app.py        rồi mở http://127.0.0.1:7860
Cần:   thư mục ckpt/ (checkpoint fold 0), enhancer_thresholds.json, thư mục anh_mau/ (ảnh mẫu, tùy chọn).
Code đặc trưng, mô hình và ENH chép từ notebook đồ án (DoAn_demo_full / v10).
"""
import os, sys, json, math, time, glob
from pathlib import Path
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import numpy as np, cv2, torch, torch.nn as nn, timm, pandas as pd
from skimage.feature import local_binary_pattern
import gradio as gr

HERE = Path(__file__).resolve().parent
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
DEVICE = torch.device("cpu")
IMG, HAND_DIM, LITE_RES = 224, 1906, 112
CLASSES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
VI = {"Bacterialblight": "Bạc lá", "Blast": "Đạo ôn", "Brownspot": "Đốm nâu", "Tungro": "Tungro"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

# ---------------- Đặc trưng thủ công (giống notebook) ----------------
def log_transform(img):
    return (255 * np.log1p(img.astype(np.float32)) / np.log1p(255.0)).astype(np.uint8)
def feat_mclbp(img, levels=5, P=8, R=1):
    out = []
    for c in range(3):
        lbp = local_binary_pattern(img[..., c], P, R, method="uniform").astype(np.int64)
        H, W = lbp.shape
        for L in range(1, levels + 1):
            ys, xs = np.linspace(0, H, L + 1, dtype=int), np.linspace(0, W, L + 1, dtype=int)
            for i in range(L):
                for j in range(L):
                    blk = lbp[ys[i]:ys[i+1], xs[j]:xs[j+1]]
                    out.append(np.bincount(blk.ravel(), minlength=P + 2)[:P + 2] / max(blk.size, 1))
    return np.concatenate(out).astype(np.float32)
def feat_correlogram(img, levels=4, dists=(1, 3, 5, 7)):
    q = (img // (256 // levels)).astype(np.int32)
    idx = q[..., 0] * levels * levels + q[..., 1] * levels + q[..., 2]; K = levels ** 3; out = []
    for d in dists:
        same, total = np.zeros(K), np.zeros(K)
        for a, b in [(idx[:, :-d], idx[:, d:]), (idx[:-d, :], idx[d:, :])]:
            total += np.bincount(a.ravel(), minlength=K); same += np.bincount(a[a == b], minlength=K)
        out.append(same / np.maximum(total, 1))
    return np.concatenate(out).astype(np.float32)
def handcrafted(img):
    im = log_transform(img); return np.concatenate([feat_mclbp(im), feat_correlogram(im)])
def eval_view(img):
    return cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA) if img.shape[:2] != (IMG, IMG) else img
def normf(f, st):
    return np.clip(np.nan_to_num((np.asarray(f, np.float32) - st[0]) / st[1]), -6, 6).astype(np.float32)

# ---------------- Mô hình ----------------
class Plain(nn.Module):
    def __init__(self, tid):
        super().__init__(); self.m = timm.create_model(tid, pretrained=False, num_classes=len(CLASSES))
    def forward(self, x, f=None): return self.m(x)
class TCFNet(nn.Module):
    def __init__(self, tid, hid=256):
        super().__init__()
        self.cnn = timm.create_model(tid, pretrained=False, num_classes=0); self.cnn.eval()
        with torch.no_grad(): d = self.cnn(torch.zeros(2, 3, IMG, IMG)).shape[1]
        self.hand = nn.Sequential(nn.Linear(HAND_DIM, hid), nn.BatchNorm1d(hid), nn.ReLU(), nn.Dropout(0.3))
        self.gate = nn.Linear(d + hid, 2); self.drop = nn.Dropout(0.2); self.fc = nn.Linear(d + hid, len(CLASSES))
    def forward(self, x, f):
        a, b = self.cnn(x), self.hand(f)
        w = torch.softmax(self.gate(torch.cat([a, b], 1)), 1) * 2
        return self.fc(self.drop(torch.cat([a * w[:, :1], b * w[:, 1:]], 1)))

WANT = [  # (nhãn trên giao diện, tên tệp checkpoint, đặc trưng lite?)
    ("EfficientViT-B0 + RobustAug (khuyến nghị) · học Sethy + Paddy", "EfficientViT-B0_RobustAug_S_P___f0", False),
    ("TCF-MNv4-lite-R (lai TCF) · học Sethy + Paddy", "TCF-MNv4-lite-R_S_P___f0", True),
    ("TCF-MNv4-R (lai TCF) · học Sethy", "TCF-MNv4-R__f0", False),
    ("MobileNetV4-S + RobustAug · học Sethy + Paddy", "MobileNetV4-S_RobustAug_S_P___f0", False),
]
MODELS = {}
for lab, ck, lite in WANT:
    p = HERE / "ckpt" / f"{ck}.pt"
    if not p.exists(): continue
    c = torch.load(p, map_location="cpu", weights_only=False); meta = c["meta"]
    net = TCFNet(meta["tid"]) if meta["kind"] == "tcf" else Plain(meta["tid"])
    net.load_state_dict(c["state"]); net.eval()
    st = (np.array(meta["stats"][0], np.float32), np.array(meta["stats"][1], np.float32)) if meta["kind"] == "tcf" else None
    MODELS[lab] = (net, st, lite); print("Đã nạp:", lab)
if not MODELS: sys.exit("Không thấy checkpoint nào trong thư mục ckpt/. Xem HUONG_DAN.md.")
DEFAULT_MODEL = next(iter(MODELS))

# ---------------- Suy giảm và nâng cao ảnh ----------------
def _clip(a): return np.clip(a, 0, 255).astype(np.uint8)
def gauss_noise(img, s, rng): return _clip(img.astype(np.float32) + rng.normal(0, s, img.shape))
def gauss_blur(img, s): return cv2.GaussianBlur(img, (0, 0), s)
def brightness(img, f): return _clip(img.astype(np.float32) * f)
def jpeg(img, q):
    _, b = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.cvtColor(cv2.imdecode(b, 1), cv2.COLOR_BGR2RGB)
LEVELS = {"Nhiễu Gauss": [0, 15, 30, 45], "Nhòe": [0, 1, 2, 3], "Tối": [1, 0.6, 0.4, 0.25]}
KINDS = ["Không", "Nhiễu Gauss", "Nhòe", "Tối", "JPEG", "Tối + nhòe + nhiễu"]
def degrade(img, kind, lv, seed=0):
    rng = np.random.default_rng(seed); lv = int(lv)
    if kind == "Không" or lv == 0: return img
    if kind == "Nhiễu Gauss": return gauss_noise(img, LEVELS[kind][lv], rng)
    if kind == "Nhòe": return gauss_blur(img, LEVELS[kind][lv])
    if kind == "Tối": return brightness(img, LEVELS[kind][lv])
    if kind == "JPEG": return jpeg(img, [95, 40, 20, 10][lv])
    out = gauss_blur(img, [0, 1, 2, 2][lv]); out = brightness(out, [1, 0.6, 0.45, 0.35][lv])
    return gauss_noise(out, [0, 10, 20, 30][lv], rng)

_IMM = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
def noise_sigma(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32); H, W = g.shape
    return float(np.abs(cv2.filter2D(g, -1, _IMM))[1:-1, 1:-1].sum() * math.sqrt(math.pi / 2) / (6 * (W - 2) * (H - 2)))
def sharpness(img): return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
def sp_ratio(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return float(((np.abs(g.astype(np.int16) - cv2.medianBlur(g, 3)) > 60) & ((g < 20) | (g > 235))).mean())
def lightness(img): return float(cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 2].mean() / 255)
class Enhancer:
    nlm = 0.9
    def __init__(self, thr): self.__dict__.update(thr)
    def __call__(self, img):
        log, out = [], img
        if sp_ratio(out) > self.t_sp: out = cv2.medianBlur(out, 3); log.append("lọc trung vị")
        sg = noise_sigma(out)
        if sg > self.t_noise:
            h = float(np.clip(self.nlm * sg, 3, 30)); out = cv2.fastNlMeansDenoisingColored(out, None, h, h, 7, 21)
            log.append(f"khử nhiễu NLM (σ≈{sg:.0f})")
        v = lightness(out)
        if v < self.v_lo or v > self.v_hi:
            gamma = float(np.clip(math.log(max(self.v_mid, 1e-3)) / math.log(float(np.clip(v, 0.02, 0.98))), 0.4, 3.0))
            lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255, 0, 255).astype(np.uint8)
            out = cv2.LUT(out, lut); log.append(f"cân bằng sáng (γ={gamma:.2f})")
        if sharpness(out) < self.t_sharp:
            b = cv2.GaussianBlur(out, (0, 0), 1.5); out = cv2.addWeighted(out, 1.8, b, -0.8, 0); log.append("làm nét")
        return out, log
class EnhLite(Enhancer): nlm = 0.45
THR = json.load(open(HERE / "enhancer_thresholds.json"))
ENH_MODES = {"Không xử lý": None, "ENH-lite (khuyến nghị)": EnhLite(THR), "ENH đầy đủ": Enhancer(THR)}

# ---------------- Dự đoán, Grad-CAM ----------------
def to_x(img):
    x = torch.from_numpy(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())[None]
    return x
def feats(st, lite, img):
    if st is None: return torch.zeros(1, 1)
    src = cv2.resize(img, (LITE_RES, LITE_RES), interpolation=cv2.INTER_AREA) if lite else img
    return torch.from_numpy(normf(handcrafted(src)[None], st))
def run_one(net, st, lite, img):
    t0 = time.perf_counter(); x = to_x(img); f = feats(st, lite, img)
    with torch.no_grad(): p = torch.softmax(net(x, f).float(), 1)[0].numpy()
    return p, (time.perf_counter() - t0) * 1000, x, f
def gradcam(net, x, f, cls):
    acts = {}
    def hook(m, i, o):
        if torch.is_tensor(o) and o.dim() == 4 and o.requires_grad and min(o.shape[1:]) > 1 and sorted(o.shape[1:])[1] >= 3:
            acts["a"] = o; o.retain_grad()
    body = net.cnn if hasattr(net, "cnn") else net.m
    hs = [m.register_forward_hook(hook) for m in body.modules() if len(list(m.children())) == 0]
    try:
        with torch.enable_grad():
            x = x.clone().requires_grad_(True); out = net(x, f); net.zero_grad(); out[0, cls].backward()
        a = acts.get("a")
        if a is None or a.grad is None: return None
        A, G = a.detach()[0], a.grad.detach()[0]
        cam = torch.relu((G.mean((1, 2), keepdim=True) * A).sum(0)).numpy()
        return cam / (cam.max() + 1e-8)
    except Exception as e:
        print("Grad-CAM lỗi:", e); return None
    finally:
        for h in hs: h.remove()
def overlay(img, cam):
    if cam is None: return img
    c = cv2.resize(cam, (img.shape[1], img.shape[0])); hm = cv2.applyColorMap(np.uint8(255 * c), cv2.COLORMAP_JET)[..., ::-1]
    return np.uint8(0.55 * img + 0.45 * hm)
def branch_w(net, x, f):
    if not hasattr(net, "gate"): return None
    with torch.no_grad():
        a, b = net.cnn(x), net.hand(f); w = torch.softmax(net.gate(torch.cat([a, b], 1)), 1)[0].numpy()
    return w / w.sum()
def card_html(p, thr, ms, w, log):
    k = int(p.argmax()); conf = float(p[k]); ok = conf >= thr; color = "#1d5fa0" if ok else "#c0262d"
    s = (f"<div style='padding:16px;border-radius:14px;background:#eef4fa;color:#111'>"
         f"<div style='font-size:32px;font-weight:700;color:{color}'>{VI[CLASSES[k]]}</div>"
         f"<div style='font-size:17px'>Độ tin cậy <b>{conf*100:.1f}%</b> · {ms:.0f} ms trên CPU laptop</div>")
    if log: s += f"<div style='margin-top:6px'>Nâng cao ảnh đã làm: {', '.join(log)}</div>"
    if w is not None: s += f"<div style='margin-top:6px'>Đóng góp hai nhánh: mạng nhẹ {w[0]*100:.0f}% · đặc trưng thủ công {w[1]*100:.0f}%</div>"
    if not ok:
        s += ("<div style='margin-top:10px;padding:10px 14px;border-radius:10px;background:#fdecec;color:#8a1c1c;font-weight:600'>"
              f"Ảnh chưa đủ rõ hoặc khác dữ liệu huấn luyện (độ tin cậy dưới {thr*100:.0f}%). "
              "Hãy chụp lại gần hơn, đủ sáng, giữ máy chắc tay.</div>")
    return s + "</div>"
def prep(img):
    a = np.asarray(img.convert("RGB") if hasattr(img, "convert") else img)[..., :3]
    return eval_view(np.ascontiguousarray(a))
def analyze(img, model_name, kind, lv, enh_name, thr):
    if img is None: return None, "<i>Hãy tải ảnh hoặc chọn ảnh mẫu.</i>", None, None, None
    net, st, lite = MODELS[model_name]
    deg = degrade(prep(img), kind, lv); fn = ENH_MODES[enh_name]
    enh, log = (deg, []) if fn is None else fn(deg)
    p, ms, x, f = run_one(net, st, lite, enh)
    cam = gradcam(net, x, f, int(p.argmax()))
    return ({VI[c]: float(v) for c, v in zip(CLASSES, p)}, card_html(p, thr, ms, branch_w(net, x, f), log),
            deg, enh, overlay(enh, cam))
def compare(img, kind, lv, enh_name):
    if img is None: return pd.DataFrame()
    deg = degrade(prep(img), kind, lv); fn = ENH_MODES[enh_name]
    enh = deg if fn is None else fn(deg)[0]; rows = []
    for lab, (net, st, lite) in MODELS.items():
        run_one(net, st, lite, enh)                                  # chạy khởi động
        ts = [];
        for _ in range(3):
            p, ms, _, _ = run_one(net, st, lite, enh); ts.append(ms)
        k = int(p.argmax())
        rows.append({"Mô hình": lab, "Dự đoán": VI[CLASSES[k]], "Độ tin cậy (%)": round(float(p[k]) * 100, 1),
                     "Thời gian (ms, CPU laptop)": round(float(np.median(ts)), 1)})
    return pd.DataFrame(rows)

EX = sorted(glob.glob(str(HERE / "anh_mau" / "*.*")))
EXAMPLES = [[e] for e in EX if e.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))]
INTRO = ("<div style='background:#1d5fa0;color:white;padding:16px 22px;border-radius:14px'>"
         "<div style='font-size:26px;font-weight:700'>Nhận dạng bệnh lá lúa trên ảnh suy giảm</div>"
         "<div style='margin-top:4px'>Đồ án Thị giác máy tính và nhận dạng mẫu · HUIT · GVHD: TS. Phùng Thế Bảo · "
         "Bùi Lê Thanh Ngân, Nguyễn Đức Huy, Nguyễn Thành Long · chạy trên CPU, không cần mạng</div></div>")
ABOUT = """### Kết quả chính (5 seed × 5 fold, chia theo nhóm ảnh gần trùng)
| Cấu hình | F1 ảnh sạch | mCA 24 điều kiện | Samsung Galaxy A32 |
|---|---|---|---|
| EfficientViT-B0 + RobustAug | 96,4% | 92,7% | 95 ms |
| TCF-MNv4-R | 96,5% | 92,0% | 254 ms |
| MobileNetV4-S + RobustAug | 91,8% | 84,7% | 127 ms |
| DeiT-Tiny + RobustAug | 96,7% | 94,3% | 635 ms |

- Chia ngẫu nhiên thổi phồng điểm: ba phương pháp đã công bố trên bộ Sethy giảm 9,5–17,6 điểm khi chia đúng.
- Chỉ thêm dropout đã đạt khoảng 80% mức tăng của TCF; khuyến nghị triển khai EfficientViT-B0 + RobustAug + ENH-lite.
- Mô hình học trên ảnh cận cảnh chưa đáng tin với ảnh ruộng: demo nhắc chụp lại khi độ tin cậy thấp.

### Mô hình chạy trong demo
Ba checkpoint fold 0 của notebook v10, **huấn luyện trộn Sethy + Paddy Doctor** (4 bệnh chung), nên nhận được cả ảnh chụp ngoài ruộng kiểu Paddy Doctor. Bảng trên là các mô hình chỉ học Sethy. Macro F1 của bản trộn (5 fold):

| Mô hình trong demo | Kiểm tra trên Sethy | Kiểm tra trên Paddy Doctor |
|---|---|---|
| EfficientViT-B0 + RobustAug | 96,5% | 96,8% |
| TCF-MNv4-lite-R | 95,7% | 93,6% |
| MobileNetV4-S + RobustAug | 93,8% | 82,3% |

Huấn luyện trộn chưa giúp trên miền thứ ba (RiceLeafBD dưới 50%). Ảnh mẫu lấy từ tập kiểm tra fold 0, mô hình chưa thấy khi học.

Mã nguồn: github.com/BuiLeThanhNgan/TCF-Net-rice-leaf"""

with gr.Blocks(title="Bệnh lá lúa · TCF-Net") as demo:
    gr.HTML(INTRO)
    with gr.Tab("Nhận dạng"):
        with gr.Row():
            with gr.Column(scale=5):
                inp = gr.Image(type="pil", label="Ảnh lá lúa", height=300)
                if EXAMPLES: gr.Examples(EXAMPLES, inputs=inp, label="Ảnh mẫu")
                mdl = gr.Dropdown(list(MODELS), value=DEFAULT_MODEL, label="Mô hình")
                with gr.Row():
                    kind = gr.Dropdown(KINDS, value="Không", label="Làm hỏng ảnh (mô phỏng)")
                    lv = gr.Slider(0, 3, value=0, step=1, label="Mức")
                enh = gr.Radio(list(ENH_MODES), value="ENH-lite (khuyến nghị)", label="Nâng cao ảnh trước khi dự đoán")
                thr = gr.Slider(0.5, 0.95, value=0.7, step=0.05, label="Ngưỡng tin cậy để nhắc chụp lại")
                btn = gr.Button("Nhận dạng", variant="primary")
            with gr.Column(scale=6):
                card = gr.HTML()
                lab = gr.Label(num_top_classes=4, label="Xác suất 4 bệnh")
                with gr.Row():
                    im_deg = gr.Image(label="Ảnh đưa vào", height=220)
                    im_enh = gr.Image(label="Sau nâng cao ảnh", height=220)
                    im_cam = gr.Image(label="Grad-CAM", height=220)
        ins = [inp, mdl, kind, lv, enh, thr]; outs = [lab, card, im_deg, im_enh, im_cam]
        btn.click(analyze, ins, outs)
        for c in (inp, mdl, kind, lv, enh): c.change(analyze, ins, outs)
    with gr.Tab("So sánh mô hình"):
        gr.Markdown("Cùng một ảnh, cùng cách làm hỏng và nâng cao ảnh, chạy qua tất cả mô hình; thời gian là trung vị 3 lần trên CPU laptop.")
        with gr.Row():
            inp2 = gr.Image(type="pil", label="Ảnh lá lúa", height=260)
            with gr.Column():
                kind2 = gr.Dropdown(KINDS, value="Không", label="Làm hỏng ảnh")
                lv2 = gr.Slider(0, 3, value=0, step=1, label="Mức")
                enh2 = gr.Radio(list(ENH_MODES), value="ENH-lite (khuyến nghị)", label="Nâng cao ảnh")
                btn2 = gr.Button("So sánh", variant="primary")
        if EXAMPLES: gr.Examples(EXAMPLES, inputs=inp2)
        tbl = gr.Dataframe(label="Kết quả")
        btn2.click(compare, [inp2, kind2, lv2, enh2], tbl)
    with gr.Tab("Về đồ án"):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)), inbrowser=True)
