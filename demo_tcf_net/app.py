"""Demo TCF-Net: cùng một ảnh, so mô hình bài báo gốc với TCF-Net. Chạy trên CPU laptop, sau khi cài xong không cần mạng."""
import os, sys, math, time, glob, socket
from pathlib import Path
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, cv2, torch, torch.nn as nn, timm
from skimage.feature import local_binary_pattern
import gradio as gr

HERE = Path(__file__).resolve().parent
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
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

# ---------------- TCF-Net ----------------
class TCFNet(nn.Module):
    """co_cong=False: TCF-Net trong báo cáo (ghép trực tiếp). co_cong=True: checkpoint TCF-lite (có trọng số hai nhánh)."""
    def __init__(self, tid, co_cong, hid=256):
        super().__init__()
        self.cnn = timm.create_model(tid, pretrained=False, num_classes=0); self.cnn.eval()
        with torch.no_grad(): d = self.cnn(torch.zeros(2, 3, IMG, IMG)).shape[1]
        self.hand = nn.Sequential(nn.Linear(HAND_DIM, hid), nn.BatchNorm1d(hid), nn.ReLU(), nn.Dropout(0.3))
        if co_cong: self.gate = nn.Linear(d + hid, 2)
        self.drop = nn.Dropout(0.2); self.fc = nn.Linear(d + hid, len(CLASSES)); self.co_cong = co_cong
    def forward(self, x, f):
        a, b = self.cnn(x), self.hand(f)
        if self.co_cong:
            w = torch.softmax(self.gate(torch.cat([a, b], 1)), 1) * 2; a, b = a * w[:, :1], b * w[:, 1:]
        return self.fc(self.drop(torch.cat([a, b], 1)))
def _nap():
    day_du = sorted(glob.glob(str(HERE / "mo_hinh" / "TCF-Net_s*__f0.pt")))
    p = day_du[0] if day_du else str(HERE / "mo_hinh" / "TCF_lite.pt")
    c = torch.load(p, map_location="cpu", weights_only=False); st = c["meta"]["stats"]
    net = TCFNet(c["meta"]["tid"], any(k.startswith("gate") for k in c["state"])); net.load_state_dict(c["state"]); net.eval()
    return net, (np.array(st[0], np.float32), np.array(st[1], np.float32)), not day_du
NET, STATS, LITE = _nap()
TEN = "TCF-Net (bản rút gọn TCF-lite)" if LITE else "TCF-Net"
G = np.load(HERE / "mo_hinh" / "bai_bao_goc.npz")
print("Mô hình đang dùng:", TEN, "| Bài báo gốc: MCLBP + Correlogram + SVM")

# ---------------- Làm xấu ảnh: cùng mức với báo cáo (Bảng 4.5) ----------------
def _clip(a): return np.clip(a, 0, 255).astype(np.uint8)
KINDS = ["Không (ảnh rõ)", "Nhiễu Gauss", "Nhiễu muối tiêu", "Nhòe Gauss", "Nhòe chuyển động", "Tối"]
def degrade(img, kind, lv):
    rng = np.random.default_rng(0); k = int(lv) - 1
    if kind == "Nhiễu Gauss": return _clip(img.astype(np.float32) + rng.normal(0, (10, 25, 40)[k], img.shape))
    if kind == "Nhiễu muối tiêu":
        o, r, p = img.copy(), rng.random(img.shape[:2]), (.02, .05, .10)[k]; o[r < p / 2] = 0; o[r > 1 - p / 2] = 255; return o
    if kind == "Nhòe Gauss": return cv2.GaussianBlur(img, (0, 0), (1, 2, 3)[k])
    if kind == "Nhòe chuyển động":
        n = (7, 11, 15)[k]; K = np.zeros((n, n), np.float32); K[n // 2] = 1 / n; return cv2.filter2D(img, -1, K, borderType=cv2.BORDER_REFLECT)
    if kind == "Tối": return _clip(img.astype(np.float32) * (.6, .4, .25)[k])
    return img

# ---------------- Dự đoán ----------------
def to_x(img): return torch.from_numpy(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())[None]
def bai_goc(img):
    return int((((handcrafted(img) - G["mean"]) / G["scale"]) @ G["coef"].T + G["b"]).argmax())
def tcf(img):
    t0 = time.perf_counter(); src = cv2.resize(img, (LITE_RES, LITE_RES), interpolation=cv2.INTER_AREA) if LITE else img
    x, f = to_x(img), torch.from_numpy(normf(handcrafted(src)[None], STATS))
    with torch.no_grad(): p = torch.softmax(NET(x, f).float(), 1)[0].numpy()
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
def prep(img):
    return eval_view(np.ascontiguousarray(np.asarray(img.convert("RGB"))))
def card(tieu_de, benh, mau, nen, phu=""):
    return (f"<div style='padding:18px;border-radius:14px;background:{nen};color:#111;min-height:150px'><div style='font-size:17px;color:#444'>{tieu_de}</div>"
            f"<div style='font-size:36px;font-weight:700;color:{mau};margin:6px 0'>{benh}</div><div style='font-size:16px'>{phu}</div></div>")
def analyze(img, kind, lv):
    if img is None: return "", "<i>Hãy chọn ảnh mẫu hoặc tải ảnh lên.</i>", None, None
    im = degrade(prep(img), kind, lv); g = bai_goc(im); p, ms, x, f = tcf(im); k = int(p.argmax()); c = float(p[k])
    phu = f"Độ tin cậy <b>{c*100:.1f}%</b>".replace(".", ",") + f" · {ms:.0f} ms"
    if c < .7: phu += "<div style='margin-top:8px;padding:8px 12px;border-radius:8px;background:#fdecec;color:#8a1c1c;font-weight:600'>Độ tin cậy dưới 70%. Hãy chụp lại ảnh rõ hơn.</div>"
    return (card("Bài báo gốc", VI[CLASSES[g]], "#444", "#eef0f3", "MCLBP + Correlogram + SVM"), card(TEN, VI[CLASSES[k]], "#004A99", "#e6f0fb", phu),
            im, overlay(im, gradcam(NET, x, f, k)))

EX = sorted(glob.glob(str(HERE / "anh_mau" / "*.png")))
NHAN = {"Bac_la": "Bạc lá", "Dao_on": "Đạo ôn", "Dom_nau": "Đốm nâu", "Tungro": "Tungro"}
NHAN_EX = [next(v for k, v in NHAN.items() if k in Path(e).stem) + (" " + Path(e).stem[-1] if Path(e).stem[-1].isdigit() else "") for e in EX]
INTRO = ("<div style='background:#004A99;color:white;padding:14px 22px;border-radius:14px'><div style='font-size:25px;font-weight:700;color:white'>TCF-Net: nhận dạng bệnh lá lúa trên ảnh nhòe, nhiễu</div>"
         "<div style='margin-top:4px;color:white'>HUIT · GVHD: TS. Phùng Thế Bảo · Bùi Lê Thanh Ngân, Nguyễn Đức Huy, Nguyễn Thành Long</div></div>")
ABOUT = """### Kết quả chính trong báo cáo (cùng dữ liệu, cùng cách chia; TCF-Net: 3 seed × 5 fold)
| Mô hình | Ảnh rõ | Ảnh nhòe, nhiễu |
|---|---|---|
| Bài báo gốc | 78,9% | 49,8% |
| Bài báo gốc, có học ảnh xấu | 76,9% | 70,8% |
| **TCF-Net** | **93,4%** | **90,8%** |

Ảnh mẫu trong demo chỉ để minh họa. Kết luận dựa trên các bảng số liệu ở trên.

Khi độ tin cậy dưới 70%, ứng dụng nhắc chụp lại. Ảnh rất tối vẫn là điểm yếu của mô hình."""
with gr.Blocks(title="Demo TCF-Net", theme=gr.themes.Default(font=["Segoe UI", "Arial", "sans-serif"], font_mono=["Consolas", "monospace"])) as demo:
    gr.HTML(INTRO)
    with gr.Tab("Nhận dạng"):
        with gr.Row():
            with gr.Column(scale=4):
                inp = gr.Image(type="pil", label="1. Chọn ảnh lá lúa", height=190, sources=["upload"])
                gr.Examples([[e] for e in EX], inputs=inp, label="Ảnh mẫu, ghi theo bệnh thật (bấm để chọn)", example_labels=NHAN_EX)
                kind = gr.Radio(KINDS, value=KINDS[0], label="2. Làm xấu ảnh"); lv = gr.Radio([1, 2, 3], value=3, label="Mức (3 là nặng nhất)")
                btn = gr.Button("Nhận dạng", variant="primary")
            with gr.Column(scale=7):
                with gr.Row(): c1 = gr.HTML(); c2 = gr.HTML()
                with gr.Row(): im1 = gr.Image(label="Ảnh đưa vào mô hình", height=300); im2 = gr.Image(label="Vùng TCF-Net chú ý (Grad-CAM)", height=300)
        ins, outs = [inp, kind, lv], [c1, c2, im1, im2]; btn.click(analyze, ins, outs, show_progress="hidden")
        for q in (inp, kind, lv): q.change(analyze, ins, outs, show_progress="hidden")
    with gr.Tab("Kết quả trong báo cáo"): gr.Markdown(ABOUT)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    while True:                                         # cổng đang bận thì dùng cổng kế tiếp
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)): break
        port += 1
    if "--kiem-tra" in sys.argv:
        from PIL import Image
        for e, n in zip(EX, NHAN_EX): im = prep(Image.open(e)); print(n, "| bài gốc:", VI[CLASSES[bai_goc(im)]], "| TCF-Net:", VI[CLASSES[int(tcf(im)[0].argmax())]])
        print("Demo chạy tốt."); sys.exit(0)
    demo.launch(server_name="127.0.0.1", server_port=port, inbrowser=not os.environ.get("KHONG_MO"))
