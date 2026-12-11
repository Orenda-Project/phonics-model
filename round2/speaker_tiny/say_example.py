import json, numpy as np, onnxruntime as ort, soundfile as sf
meta = json.load(open("tiny_speaker_meta.json"))                       # sound ids, voice ids, method ids
sess = ort.InferenceSession("tiny_speaker_fp16.onnx", providers=["CPUExecutionProvider"])
def say(sounds, ms, voice="alice", method="seedvc"):                    # sounds: list of ids, ms: list of lengths in ms (one per sound)
    ids = np.array([[meta["sounds"].index(s) for s in sounds]], np.int64)
    frames = np.array([[1 + round(m / 1000 * 22050 / 256) for m in ms]], np.int64)
    return sess.run(None, {"sound_ids": ids, "frames": frames, "voice": np.array([meta["voices"].index(voice)], np.int64),
                           "method": np.array([meta["methods"].index(method)], np.int64)})[0][0]
sf.write("s.wav", say(["cons-s"], [700]), 22050)                        # the sound /s/, 0.7 s
sf.write("cat.wav", say(["stop-ck", "short-a", "stop-t"], [150, 300, 150]), 22050)   # a 3-sound call (blending quality not tested)
