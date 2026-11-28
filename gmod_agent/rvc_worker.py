"""Voice conversion worker, run with Applio's own Python (not this package's).

Keeps one RVC model loaded and converts WAV files on request. Protocol on stdin/stdout, one
JSON object per line:
    -> {"in": "a.wav", "out": "b.wav", "pitch": 0}
    <- {"ok": true, "seconds": 0.42}      or      {"ok": false, "error": "..."}
Startup prints {"ready": true} once the model is loaded. Everything Applio prints goes to
stderr so it never mixes with the protocol.

Usage: python rvc_worker.py <applio backend dir> <applio runtime dir> <model.pth> [<model.index>]
(the runtime dir holds rvc/models: the embedder and pitch models)
"""

import json
import os
import sys
import time


def main() -> None:
    backend, runtime, pth = sys.argv[1], sys.argv[2], sys.argv[3]
    index = sys.argv[4] if len(sys.argv) > 4 else ""
    proto = sys.stdout
    sys.stdout = sys.stderr
    os.chdir(runtime)
    sys.path.insert(0, backend)
    from rvc.infer.infer import VoiceConverter  # noqa: E402

    vc = VoiceConverter()
    settings = dict(model_path=pth, index_path=index, f0_method="rmvpe", index_rate=0.3,
                    protect=0.33, volume_envelope=1.0, export_format="WAV", embedder_model="contentvec")

    def reply(obj):
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    # Warm up: loads the model, the embedder and the pitch extractor once.
    warm = os.path.join(os.environ.get("TEMP", "."), "gmod-agent-rvc-warm.wav")
    try:
        import numpy as np
        import soundfile as sf

        sf.write(warm, (0.1 * np.sin(2 * np.pi * 140 * np.arange(16000) / 16000)).astype("float32"), 16000)
        vc.convert_audio(audio_input_path=warm, audio_output_path=warm + ".out.wav", pitch=0, **settings)
    except Exception as exc:
        reply({"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        return
    reply({"ready": True})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            t0 = time.time()
            vc.convert_audio(audio_input_path=req["in"], audio_output_path=req["out"],
                             pitch=int(req.get("pitch", 0)), **settings)
            if not os.path.exists(req["out"]):
                raise RuntimeError("no output written")
            reply({"ok": True, "seconds": round(time.time() - t0, 2)})
        except Exception as exc:
            reply({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
