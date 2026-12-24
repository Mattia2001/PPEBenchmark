"""Export the frozen seed-10 actor and VecNormalize observations for Android.

The mobile runtime uses only the actor; the critic and reward normalizer are
training/evaluation machinery and must not affect on-device actions.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO

from observation_ablation import FEATURES_21F


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/hybrid30_flow_21f_price004_multiseed_20261120/seed10"
DEST = ROOT.parent.parent / "PPEMobilePlatform/app/src/main/assets/policy"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    checkpoint = RUN / "recurrent_ppo.zip"
    normalizer_path = RUN / "vecnormalize.pkl"
    assert sha256(checkpoint) == "802216ee8a4973720cd880e79a33eeb13627cac2db3a12909c65a1412495b130"
    assert sha256(normalizer_path) == "aba0cd6e6576aae499921f0edbe6cbca117cb1a87153eb3378e5ea85eab7080b"
    model = RecurrentPPO.load(checkpoint, device="cpu")
    with normalizer_path.open("rb") as handle:
        normalizer = pickle.load(handle)
    assert model.observation_space.shape == (21,)
    assert normalizer.norm_obs and len(normalizer.obs_rms.mean) == 21
    state = model.policy.state_dict()
    names = (
        "lstm_actor.weight_ih_l0", "lstm_actor.weight_hh_l0",
        "lstm_actor.bias_ih_l0", "lstm_actor.bias_hh_l0",
        "mlp_extractor.policy_net.0.weight", "mlp_extractor.policy_net.0.bias",
        "action_net.weight", "action_net.bias",
    )
    payload = {
        "format": "ppe-recurrent-ppo-actor-v1",
        "checkpoint_sha256": sha256(checkpoint),
        "normalizer_sha256": sha256(normalizer_path),
        "features": FEATURES_21F,
        "obs_mean": normalizer.obs_rms.mean.tolist(),
        "obs_var": normalizer.obs_rms.var.tolist(),
        "obs_epsilon": normalizer.epsilon,
        "obs_clip": normalizer.clip_obs,
        "weights": {name: state[name].cpu().numpy().tolist() for name in names},
    }
    DEST.mkdir(parents=True, exist_ok=True)
    target = DEST / "ppe_recurrent_ppo_21f_seed10_price004.json"
    target.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    # Golden recurrent trajectory: the state is deliberately NOT reset between
    # samples, matching one live experiment after its forced first LOCAL step.
    rng = np.random.default_rng(20261124)
    samples = []
    hidden = None
    for index in range(8):
        raw = rng.uniform(0.0, 1.0, size=21).astype(np.float32)
        raw[0:3] = [1.0, float(index % 2), 0.0]
        raw[3:6] = [1.0, 0.2 + index / 10, 0.1 + index / 20]
        normalized = np.clip((raw - normalizer.obs_rms.mean) /
                             np.sqrt(normalizer.obs_rms.var + normalizer.epsilon),
                             -normalizer.clip_obs, normalizer.clip_obs).astype(np.float32)
        action, hidden = model.predict(normalized, state=hidden,
                                       episode_start=np.array([index == 0]),
                                       deterministic=True)
        import torch
        with torch.no_grad():
            tensor = torch.as_tensor(normalized).reshape(1, 1, -1)
            if index == 0:
                actor_h = torch.zeros(1, 1, 32)
                actor_c = torch.zeros(1, 1, 32)
            sequence, (actor_h, actor_c) = model.policy.lstm_actor(tensor, (actor_h, actor_c))
            latent = model.policy.mlp_extractor.forward_actor(sequence.reshape(1, -1))
            logits = model.policy.action_net(latent)
            p_remote = torch.softmax(logits, dim=-1)[0, 1].item()
        samples.append({"raw": raw.tolist(), "p_remote": p_remote,
                        "action": int(action.item())})
    golden = DEST / "ppe_recurrent_ppo_21f_seed10_golden.json"
    golden.write_text(json.dumps(samples, separators=(",", ":")), encoding="utf-8")
    print(target, target.stat().st_size, golden)


if __name__ == "__main__":
    main()
