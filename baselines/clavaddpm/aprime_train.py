"""A′ ablation training — retrain ClavaDDPM as a 'conditional (T=observed)' diffusion. Family A′.

Method (CSDI/imputation-style conditional training — no architecture change):
  at every training step, leave only the t_offset dimension unnoised (always clean real T) and exclude
  it from the loss → the denoiser natively learns the conditional p(X | T, label), "reconstruct X while
  seeing a clean T". Sampling is stx_treatment.py --treatment aprime (keep a clean T′ fixed on the t dim).

Purpose: comparison with useg (RePaint clamp, a no-retraining approximation): if the coupling (ρ(t,·))
recovers, "A's non-recovery is due to the approximate conditioning"; if not, attribute it to "a limit of
the row-exchangeable structure itself".

Repo unmodified — replace only GaussianMultinomialDiffusion in the pipeline_utils namespace with the
subclass (train_model line 549 and train_classifier line 768 reference this name → the classifier is also
trained consistently with t-clean input). Clustering reuses the existing cluster_ckpt (same clusters → no comparison contamination).

  venv/bin/python aprime_train.py --ds berka
Saves: work/{ds}/workspace/{ds}_clava/models/account_trans_aprime_ckpt.pkl
(note: the ckpt's diffusion is an APrimeDiffusion instance — the loading side must import this module for
pickle to find the class. stx_treatment.py --treatment aprime handles this.)
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "repo")
sys.path.insert(0, REPO)

import torch  # noqa: E402
from tab_ddpm import GaussianMultinomialDiffusion  # noqa: E402
from tab_ddpm.utils import index_to_log_onehot  # noqa: E402


class APrimeDiffusion(GaussianMultinomialDiffusion):
    """Diffusion that treats t_offset (the TCOL column of the gaussian block) as an 'observed condition'.

    Module-level definition required — the training-result pickle references the class by path.
    """

    TCOL = 0  # df_info['num_cols'][0] == 't_offset' (confirmed by an assert after training)

    def gaussian_q_sample(self, x_start, t, noise=None):
        # in the forward process the t dimension is not noised (observed) — applied consistently to
        # both the training x_t construction and classifier training (q_sample in numerical_forward_backward_log)
        x_t = super().gaussian_q_sample(x_start, t, noise=noise)
        x_t[:, self.TCOL] = x_start[:, self.TCOL]
        return x_t

    def mixed_loss(self, x, out_dict):
        # copy of the original mixed_loss + 2 changes: ① the t dimension of x_num_t is already clean
        # via the gaussian_q_sample override ② exclude the t dimension from the loss (replace model_out
        # with the target(noise) → MSE=0 for that dimension, grad blocked)
        b = x.shape[0]
        device = x.device
        t, pt = self.sample_time(b, device, "uniform")

        x_num = x[:, :self.num_numerical_features]
        x_cat = x[:, self.num_numerical_features:]

        x_num_t = x_num
        log_x_cat_t = x_cat
        noise = None
        log_x_cat = None
        if x_num.shape[1] > 0:
            noise = torch.randn_like(x_num)
            x_num_t = self.gaussian_q_sample(x_num, t, noise=noise)
        if x_cat.shape[1] > 0:
            log_x_cat = index_to_log_onehot(x_cat.long(), self.num_classes)
            log_x_cat_t = self.q_sample(log_x_start=log_x_cat, t=t)

        x_in = torch.cat([x_num_t, log_x_cat_t], dim=1)
        model_out = self._denoise_fn(x_in, t, **out_dict)
        model_out_num = model_out[:, :self.num_numerical_features]
        model_out_cat = model_out[:, self.num_numerical_features:]

        loss_multi = torch.zeros((1,)).float()
        loss_gauss = torch.zeros((1,)).float()
        if x_cat.shape[1] > 0:
            loss_multi = self._multinomial_loss(
                model_out_cat, log_x_cat, log_x_cat_t, t, pt, out_dict) / len(self.num_classes)
        if x_num.shape[1] > 0:
            masked = model_out_num.clone()
            masked[:, self.TCOL] = noise[:, self.TCOL]  # exclude the t dimension from the loss
            loss_gauss = self._gaussian_loss(masked, x_num, x_num_t, t, noise)

        return loss_multi.mean(), loss_gauss.mean()


def main(ds, seed):
    import pipeline_utils as pu
    import pipeline_modules as pm

    torch.manual_seed(seed)
    np.random.seed(seed)

    ws = os.path.join(HERE, "work", ds, "workspace", f"{ds}_clava")
    cl = pickle.load(open(os.path.join(ws, "cluster_ckpt.pkl"), "rb"))
    configs = json.load(open(os.path.join(HERE, "work", ds, "config.json")))
    tables = cl["tables"]

    Base = pu.GaussianMultinomialDiffusion
    pu.GaussianMultinomialDiffusion = APrimeDiffusion
    try:
        child_df = tables["trans"]["df"]
        df_without_id = child_df.drop(columns=[c for c in child_df.columns if "_id" in c])
        result = pm.child_training(
            df_without_id, tables["trans"]["domain"], "account", "trans", configs)
        assert result["df_info"]["num_cols"][0] == "t_offset", \
            f"TCOL=0 assumption violated: {result['df_info']['num_cols']}"
    finally:
        pu.GaussianMultinomialDiffusion = Base

    out = os.path.join(ws, "models", "account_trans_aprime_ckpt.pkl")
    pickle.dump(result, open(out, "wb"))
    print(f"[aprime:{ds}] training done (diffusion {configs['diffusion']['iterations']} + "
          f"classifier {configs['classifier']['iterations']} iters) → {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--seed", type=int, default=9)
    a = ap.parse_args()
    main(a.ds, a.seed)
