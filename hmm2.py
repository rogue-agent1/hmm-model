import argparse, json, math

def viterbi(obs, states, start_p, trans_p, emit_p):
    V = [{}]
    path = {}
    for s in states:
        V[0][s] = start_p[s] * emit_p[s].get(obs[0], 1e-10)
        path[s] = [s]
    for t in range(1, len(obs)):
        V.append({})
        new_path = {}
        for s in states:
            probs = [(V[t-1][s0] * trans_p[s0][s] * emit_p[s].get(obs[t], 1e-10), s0) for s0 in states]
            prob, prev = max(probs)
            V[t][s] = prob
            new_path[s] = path[prev] + [s]
        path = new_path
    prob, state = max((V[-1][s], s) for s in states)
    return path[state], prob

def forward(obs, states, start_p, trans_p, emit_p):
    fwd = [{s: start_p[s] * emit_p[s].get(obs[0], 1e-10) for s in states}]
    for t in range(1, len(obs)):
        fwd.append({})
        for s in states:
            fwd[t][s] = sum(fwd[t-1][s0] * trans_p[s0][s] for s0 in states) * emit_p[s].get(obs[t], 1e-10)
    return sum(fwd[-1].values())

def main():
    p = argparse.ArgumentParser(description="HMM (Viterbi + forward)")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--file", help="JSON HMM + observations")
    args = p.parse_args()
    if args.demo:
        states = ["Sunny", "Rainy"]
        start = {"Sunny": 0.6, "Rainy": 0.4}
        trans = {"Sunny": {"Sunny": 0.7, "Rainy": 0.3}, "Rainy": {"Sunny": 0.4, "Rainy": 0.6}}
        emit = {"Sunny": {"walk": 0.6, "shop": 0.3, "clean": 0.1}, "Rainy": {"walk": 0.1, "shop": 0.4, "clean": 0.5}}
        obs = ["walk", "shop", "clean"]
        path, prob = viterbi(obs, states, start, trans, emit)
        total = forward(obs, states, start, trans, emit)
        print(f"Observations: {obs}")
        print(f"Viterbi path: {path} (prob={prob:.6f})")
        print(f"Forward prob:  {total:.6f}")
    else: p.print_help()

if __name__ == "__main__":
    main()
