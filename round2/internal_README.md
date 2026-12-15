# internal/ : INTERNAL ONLY

**These files were trained on non-commercial or research-tier data (ReadingCraft, teacher clips, Kaggle phoneme collection, L2-ARCTIC CC BY-NC, early-literacy set with doubtful licence, Hindi letter names CC BY-NC-SA). INTERNAL USE ONLY. They must not ship in any app or be put in any public place.**

- `speaker_j9int/j9int.pt`: round 9 internal joint speaker (acoustic model + BigVGAN-base vocoder), PyTorch checkpoint, 8000 steps. Machine score (v6 listener, 5 voices x 47 sounds): verifier-ok 0.221, top-1 0.345. Nobody has listened.
- `listener_v8_teacher/`: big listener teacher v8, snapshot T2_12 (`final.pt`, `verifier.pt`, `calib_v8_T2_12_2000.json`). Calibrated: clean 70 accepted / 5 wrong accepted, phone-sim 51/7, Chaski 53/15, children 73/11. Use only as an internal distillation teacher or for internal checks.
