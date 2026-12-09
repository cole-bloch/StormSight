"""Step 0: what the satellite network (2000-2015 version) sees in each outage storm's forecast-time picture.

    .venv/bin/python followup/sat_features.py -> followup/data/sat_features.parquet
One row per storm: time, picture centre, the 16 decoded outputs, 256 hidden units (h000..), 512 pooled picture
features (p000..), and the pipeline's own readings now and 6 / 12 h earlier (motion from observations only).
PyTorch only.
"""
import numpy as np
import pandas as pd
import torch

import nnlib as N


@torch.no_grad()
def main():
    fr, X = N.frames()
    net = N.encoder().to(N.DEV).eval()
    k0 = np.flatnonzero(fr.lag == 0)
    xb = N.norm(torch.from_numpy(X[k0]).to(N.DEV))
    lat = torch.tensor((fr.lat_c.to_numpy()[k0] / 30).astype(np.float32)).to(N.DEV)
    f, pooled, h, out = N.encode(net, xb, lat)
    assert torch.allclose(out, net(xb, lat), atol=1e-4)
    dec = N.decode(out, fr.lat_c.to_numpy()[k0], fr.lon_c.to_numpy()[k0])
    o = fr.iloc[k0][["storm_id", "time", "lat_c", "lon_c", "clipped", "r_lat", "r_lon", "r_vmax", "r_mslp"]].reset_index(drop=True)
    for c, v in dec.items():
        o[f"n15_{c}"] = v                                   # the 2000-2015 network's own reading of this picture
    for lag in (6, 12):
        e = fr[fr.lag == lag].set_index("storm_id").reindex(o.storm_id)
        o[f"r_lat_m{lag}"], o[f"r_lon_m{lag}"], o[f"r_vmax_m{lag}"] = e.r_lat.to_numpy(), e.r_lon.to_numpy(), e.r_vmax.to_numpy()
    H, P = h.cpu().numpy(), pooled.cpu().numpy()
    o = pd.concat([o, pd.DataFrame(H, columns=[f"h{i:03d}" for i in range(256)]), pd.DataFrame(P, columns=[f"p{i:03d}" for i in range(512)])], axis=1)
    o.to_parquet(N.HERE / "data/sat_features.parquet", index=False)
    hp = [c for c in o if c[0] in "hp" and c[1:].isdigit()]
    print(f"{len(o)} storms; NaN in h/p: {int(o[hp].isna().sum().sum())}; hidden units that vary: {(H.std(0) > 1e-6).sum()}; "
          f"clipped centres: {int(o.clipped.sum())}; with reading 6 h earlier: {o.r_lat_m6.notna().sum()}, 12 h earlier: {o.r_lat_m12.notna().sum()}")
    print("frames per lag:", fr.groupby("lag").size().to_dict())
    print(f"2000-2015 network vs pipeline reading at t0: wind diff mean {np.abs(o.n15_vmax_kt - o.r_vmax).mean():.1f} kt, "
          f"centre diff {np.hypot((o.n15_lat - o.r_lat) * 111.19, (o.n15_lon - o.r_lon) * 111.19 * np.cos(np.radians(o.r_lat))).mean():.0f} km")


if __name__ == "__main__":
    main()
