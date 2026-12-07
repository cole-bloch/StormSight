"""The finalists, fixed on 2026-12-06 after the two 12 h screens and before any other table or split was run."""
ABS = dict(objective="reg:absoluteerror")
HEAD = {}
LOGIT = dict(target="logit")
LOGIT_W = dict(target="logit", wpow=0.25)
LOGIT_ABS_W = dict(target="logit", params=ABS, wpow=0.25)
LOGIT_REG = dict(target="logit", wpow=0.25, params=dict(colsample_bytree=0.5, reg_lambda=10))

FINAL = {
    "headline": [HEAD],
    "logit": [LOGIT],
    "logit + weight ^0.25": [LOGIT_W],
    "logit, abs + weight ^0.25": [LOGIT_ABS_W],
    "mean: headline + logit": [HEAD, LOGIT],
    "mean: logit + logit abs (weighted)": [LOGIT_W, LOGIT_ABS_W],
    "mean of four": [HEAD, LOGIT, LOGIT_ABS_W, LOGIT_REG],
}
