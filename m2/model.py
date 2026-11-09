"""Fragility network with a per-storm latent variable, trained by maximizing an ELBO.

For county c in storm s with inputs x_sc = [hazard h_sc, static county features]:
  shared body     g = MLP(x_sc)                               (d -> 64 -> 64, ReLU)
  storm latent    u_s ~ N(0, 1) prior,  q(u_s) = N(m_s, sigma_s^2) for each training storm
  hurdle head     pi  = sigmoid(w_pi . g + a_pi * u_s)        P(y > EPS)          ("did the grid fail at all")
  severity head   mu  = sigmoid(w_mu . g + a_mu * u_s)        Beta mean given y > EPS
                  phi = exp(w_phi . g)                         Beta precision
  timing head     log(delay + 24) ~ N(w_t . g, exp(w_s . g)^2)    hours from wind arrival to outage peak

Likelihood of the outage share (hurdle-beta):
  p(y) = (1 - pi)                                    if y <= EPS
       = pi * Beta(y; mu * phi, (1 - mu) * phi)      if y >  EPS
Loss = negative ELBO
  = -E_q[ sum_sc log p(y_sc | x_sc, u_s) + lam * sum_{sc: y >= 5%} log p(t_sc | x_sc) ] + sum_s KL(q(u_s) || N(0,1))
with the expectation estimated by one reparameterized draw u_s = m_s + sigma_s * eps per step, plus weight decay
(a Gaussian prior on the network weights, i.e. MAP for w).
"""
import numpy as np
import torch
import torch.nn as nn

from m2.data import EPS, TIMING_MIN_Y

T_SHIFT = 24.0          # delay can be slightly negative (peak before the 34-kt arrival); log(delay + 24)


class FragilityNet(nn.Module):
    def __init__(self, d_in, n_storms, width=64, p_drop=0.1):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, width), nn.ReLU(), nn.Dropout(p_drop),
                                  nn.Linear(width, width), nn.ReLU(), nn.Dropout(p_drop))
        self.head = nn.Linear(width, 5)          # logit_pi, logit_mu, log_phi, t_mean, t_logsd
        self.q_mean = nn.Parameter(torch.zeros(n_storms))
        self.q_logsd = nn.Parameter(torch.full((n_storms,), -1.0))
        self.load = nn.Parameter(torch.tensor([0.5, 0.5]))    # how strongly u_s shifts pi and mu

    def forward(self, x, u):
        o = self.head(self.body(x))
        logit_pi = o[:, 0] + self.load[0] * u
        logit_mu = o[:, 1] + self.load[1] * u
        log_phi = o[:, 2].clamp(-2, 6) + 1.0
        return logit_pi, logit_mu, log_phi, o[:, 3], o[:, 4].clamp(-3, 2)

    def kl(self):
        s2 = torch.exp(2 * self.q_logsd)
        return 0.5 * (self.q_mean ** 2 + s2 - 1 - 2 * self.q_logsd).sum()


def hurdle_beta_logp(y, logit_pi, logit_mu, log_phi):
    pos = y > EPS
    log_pi, log_1mpi = nn.functional.logsigmoid(logit_pi), nn.functional.logsigmoid(-logit_pi)
    mu, phi = torch.sigmoid(logit_mu).clamp(1e-4, 1 - 1e-4), torch.exp(log_phi)
    yc = y.clamp(EPS, 1 - 1e-4)
    a, b = mu * phi, (1 - mu) * phi
    log_beta = (torch.lgamma(a + b) - torch.lgamma(a) - torch.lgamma(b)
                + (a - 1) * torch.log(yc) + (b - 1) * torch.log1p(-yc))
    return torch.where(pos, log_pi + log_beta, log_1mpi)


def timing_logp(delay, t_mean, t_logsd):
    t = torch.log(delay.clamp(-T_SHIFT + 1, 24 * 7) + T_SHIFT)
    return -0.5 * ((t - t_mean) / torch.exp(t_logsd)) ** 2 - t_logsd - 0.5 * np.log(2 * np.pi)


def train(X, y, delay, storm_idx, n_storms, seed=0, steps=2500, lr=3e-3, wd=1e-3, lam=0.5, log_every=0):
    torch.manual_seed(seed)
    X, y = torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    d = torch.tensor(np.nan_to_num(delay, nan=0.0), dtype=torch.float32)
    has_t = torch.tensor(~np.isnan(delay) & (y.numpy() >= TIMING_MIN_Y))
    sidx = torch.tensor(storm_idx)
    net = FragilityNet(X.shape[1], n_storms)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    N = len(y)
    hist = []
    for step in range(steps):
        net.train()
        eps = torch.randn(n_storms)
        u = (net.q_mean + torch.exp(net.q_logsd) * eps)[sidx]           # reparameterization trick
        lp, lm, lf, tm, ts = net(X, u)
        nll_y = -hurdle_beta_logp(y, lp, lm, lf).sum()
        nll_t = -timing_logp(d[has_t], tm[has_t], ts[has_t]).sum()
        loss = (nll_y + lam * nll_t + net.kl()) / N                     # negative ELBO per pair
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if log_every and step % log_every == 0:
            hist.append((step, loss.item(), nll_y.item() / N, nll_t.item() / max(int(has_t.sum()), 1)))
    net.eval()
    return net, hist


@torch.no_grad()
def sample(nets, X, u, rng):
    """One predictive draw per row. u: latent value per row (shared within a scenario/storm).
    Ensemble members are drawn uniformly per call. Returns outage share and delay (hours) draws."""
    net = nets[rng.integers(len(nets))]
    lp, lm, lf, tm, ts = net(torch.tensor(X), torch.tensor(u, dtype=torch.float32))
    pi, mu, phi = torch.sigmoid(lp).numpy(), torch.sigmoid(lm).numpy(), torch.exp(lf).numpy()
    on = rng.random(len(pi)) < pi
    yb = rng.beta(np.maximum(mu * phi, 1e-3), np.maximum((1 - mu) * phi, 1e-3))
    ys = np.where(on, np.clip(yb, EPS, 1), 0.0)
    delay = np.exp(tm.numpy() + np.exp(ts.numpy()) * rng.standard_normal(len(pi))) - T_SHIFT
    return ys, delay, pi
