"""Decode 64 LP20 shots with the optional ultra-fast backend."""
import triage


def main():
    model = triage.load_pretrained("lp_1122_148", p=0.02, device="cuda")
    shots = triage.sample(model.dem, 64, seed=0)
    decoder = triage.TriageDecoder(model, acceleration="ultra-fast", seed=1)
    result = decoder.decode(shots.syndromes, shots_per_step=64)
    print(result.summary())
    print(decoder.accelerator.stats())
    print(triage.logical_error_rate(result.observables, shots.observables,
                                    rounds=model.dem.info["rounds"], k=model.dem.info["k"]))


if __name__ == "__main__":
    main()
