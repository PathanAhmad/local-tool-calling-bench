"""Run the case set across several models without taking the laptop down.

Two safeguards, because this machine has 4 GB of VRAM, about 2 GB of free system memory, and a history
of bluescreening when memory runs short:

  1. One model resident at a time. Ollama keeps a model warm for five minutes by default, so without an
     explicit eviction the next model loads beside the last one, 3.2 GB of usable VRAM cannot hold both,
     and the overflow lands in system memory. Each model is unloaded and /api/ps checked empty before
     the next is loaded.
  2. A memory floor. Available system memory is read before each model and after each case. Two readings
     in a row below the floor and the run stops, because a missing row is cheap and a bluescreen is not.

Usage: python run_guarded.py qwen2.5:1.5b llama3.2:3b [--floor-gb 1.0]
"""
import json, subprocess, sys, time, urllib.request

HOST = "http://127.0.0.1:11434"


def free_gb():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-Counter '\\Memory\\Available MBytes').CounterSamples.CookedValue"],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    return float(out) / 1024


def post(path, payload):
    req = urllib.request.Request(HOST + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def loaded():
    with urllib.request.urlopen(HOST + "/api/ps", timeout=30) as r:
        return [m["name"] for m in json.loads(r.read()).get("models", [])]


def unload_all():
    for name in loaded():
        try:
            post("/api/generate", {"model": name, "keep_alive": 0, "prompt": ""})
        except Exception as e:
            print("  could not unload %s: %s" % (name, e))
    for _ in range(30):
        if not loaded():
            return True
        time.sleep(2)
    return False


def main():
    args = sys.argv[1:]
    floor = 1.0
    if "--floor-gb" in args:
        i = args.index("--floor-gb")
        floor = float(args[i + 1])
        del args[i:i + 2]                      # drop the flag AND its value, or the value is a model name
    argv = [a for a in args if not a.startswith("--")]

    for model in argv:
        if not unload_all():
            print("STOP: a model is still resident, so the next one would load beside it.")
            return 1
        f = free_gb()
        print("\n=== %s | free memory %.2f GB | resident: %s ===" % (model, f, loaded() or "none"), flush=True)
        if f < floor + 0.4:
            print("SKIPPED %s: only %.2f GB free, floor is %.1f GB. Close some apps and rerun."
                  % (model, f, floor))
            continue
        p = subprocess.Popen([sys.executable, "bench.py", model])
        low = 0
        while p.poll() is None:
            time.sleep(5)
            if free_gb() < floor:
                low += 1
                if low >= 2:
                    p.kill()
                    print("STOPPED %s: free memory stayed under %.1f GB." % (model, floor))
                    break
            else:
                low = 0
        print("%s finished, exit %s, free memory %.2f GB" % (model, p.returncode, free_gb()), flush=True)
    unload_all()
    print("\nall done, nothing left resident:", loaded() or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
