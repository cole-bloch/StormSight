"""A small convolutional VAE trained on the 8,456 storyboard frames (64x64), with the same negative-ELBO objective as
the Milestone 2 fragility model. Outputs: generated frames, a night-to-day latent walk, reconstruction examples, and a
weather probe on the latent means (compared with CLIP and colour features in weather_ml.py).
Usage: python vae_frames.py <sprites_dir> <yt_info_dir> <clip_frames.npz> <out_dir>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SP, YT, CL, OUT = Path(sys.argv[1]), Path(sys.argv[2]), np.load(sys.argv[3]), Path(sys.argv[4])
HERE = Path(__file__).parent
VIDS, D, EPOCHS = ["gBLQ-t_tywk", "BGUTv2K_SWs"], 32, 60
torch.manual_seed(0); rng = np.random.default_rng(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

X, vid, t = [], [], []
for v in VIDS:
    info = json.load(open(YT / f"{v}.json")); sb = next(f for f in info["formats"] if f["format_id"] == "sb0")
    W, H, R, C = sb["width"], sb["height"], sb["rows"], sb["columns"]; per = 1 / sb["fps"]; n = int(info["duration"] / per)
    for k in range(len(sb["fragments"])):
        p = SP / f"{v}_{k:04d}.jpg"
        if not p.exists(): continue
        im = Image.open(p).convert("RGB")
        for j in range(R * C):
            i = k * R * C + j
            if i >= n or (j % C + 1) * W > im.width or (j // C + 1) * H > im.height: continue
            tile = im.crop(((j % C) * W, (j // C) * H, (j % C + 1) * W, (j // C + 1) * H)).resize((64, 64), Image.BILINEAR)
            X.append(np.asarray(tile, np.uint8)); vid.append(v); t.append(i * per)
X = torch.tensor(np.stack(X)).permute(0, 3, 1, 2).float() / 255; vid, t = np.array(vid), np.array(t)
assert len(X) == len(CL["emb"]) and (vid == CL["video"]).all()


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))             # noqa: E731
        u = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())           # noqa: E731
        self.enc = nn.Sequential(c(3, 32), c(32, 64), c(64, 128), c(128, 256), nn.Flatten(), nn.Linear(256 * 16, 2 * D))
        self.fc = nn.Linear(D, 256 * 16)
        self.dec = nn.Sequential(u(256, 128), u(128, 64), u(64, 32), nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def decode(self, z):
        return self.dec(self.fc(z).view(-1, 256, 4, 4))

    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, 1)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)             # reparameterization trick
        return self.decode(z), mu, logvar


def neg_elbo(x, xh, mu, logvar):
    rec = ((x - xh) ** 2).sum((1, 2, 3)) / (2 * 0.1 ** 2)                    # Gaussian likelihood, sd 0.1
    kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(1)
    return rec.mean(), kl.mean()


perm = rng.permutation(len(X)); val, tr = perm[:800], perm[800:]
net = VAE().to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3); hist = []
for ep in range(EPOCHS):
    net.train(); beta = min(1.0, (ep + 1) / 15)                              # KL warm-up
    for b in torch.tensor(rng.permutation(tr)).split(128):
        x = X[b].to(dev); xh, mu, lv = net(x); rec, kl = neg_elbo(x, xh, mu, lv)
        opt.zero_grad(); (rec + beta * kl).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        x = X[val].to(dev); xh, mu, lv = net(x); rec, kl = neg_elbo(x, xh, mu, lv)
    hist.append((ep, float(rec), float(kl)))
    if ep % 10 == 9: print(ep, hist[-1], flush=True)

net.eval()
with torch.no_grad():
    MU = torch.cat([net.enc(X[i:i + 512].to(dev)).chunk(2, 1)[0].cpu() for i in range(0, len(X), 512)]).numpy()
    dense = pd.read_csv(HERE / "leonida_weather_dense.csv")
    zN, zC = MU[(dense.pred == "N") & (dense.conf > .9)].mean(0), MU[(dense.pred == "C") & (dense.conf > .9)].mean(0)
    walk = net.decode(torch.tensor(np.array([zN + a * (zC - zN) for a in np.linspace(-0.3, 1.3, 8)]), dtype=torch.float32).to(dev)).cpu()
    samp = net.decode(torch.randn(16, D, generator=torch.Generator().manual_seed(1)).to(dev)).cpu()
    ex = val[:8]; recon = net(X[ex].to(dev))[0].cpu()

def strip(imgs):       # back to 16:9 for display
    return [Image.fromarray((im.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).resize((160, 90), Image.BICUBIC) for im in imgs]
def sheet(rows, path):
    s = Image.new("RGB", (len(rows[0]) * 164 + 4, len(rows) * 94 + 4), "#fcfcfb")
    for r, row in enumerate(rows):
        for c, im in enumerate(row): s.paste(im, (4 + c * 164, 4 + r * 94))
    s.save(path)
sheet([strip(samp[:8]), strip(samp[8:])], OUT / "vae_samples.png")
sheet([strip(walk)], OUT / "vae_walk.png")
sheet([strip(X[ex]), strip(recon)], OUT / "vae_recon.png")

# weather probe on the latent means, leave one video out (same protocol as weather_ml.py)
log = pd.read_csv(HERE / "leonida_weather_log.csv")
row = np.array([int(np.flatnonzero(vid == v)[np.argmin(np.abs(t[vid == v] - ts))]) for v, ts in zip(log.video, log.t_s)])
y = np.where(log.code.isin(list("ORF")), "X", log.code); F = MU[row]; pred = np.empty(len(y), object)
for v in VIDS:
    te = (log.video == v).to_numpy()
    pred[te] = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=3000, class_weight="balanced")).fit(F[~te], y[~te]).predict(F[te])
res = {"latent_dim": D, "epochs": EPOCHS, "n_train": int(len(tr)), "val_recon_nll": hist[-1][1], "val_kl_nats": hist[-1][2],
       "val_rmse_pixel": float(np.sqrt(hist[-1][1] * 2 * 0.01 / (3 * 64 * 64))),
       "active_dims": int((MU.var(0) > 0.01).sum()),
       "probe_lovo_accuracy": float(accuracy_score(y, pred)), "probe_lovo_kappa": float(cohen_kappa_score(y, pred))}
np.save(OUT / "vae_mu.npy", MU.astype(np.float32))
json.dump(res, open(OUT / "vae_frames.json", "w"), indent=1); print(res)
