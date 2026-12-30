"""Read back a sealed Online map and decode programs before and after a common lesson."""
import argparse
import sys
import zipfile
from pathlib import Path

from rsi23.evaluate import program
from rsi23.language import describe
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import EVIDENCE, sealed


def main(i):
    terms = ["success", "collision", "lost", "solo", "timeout"]
    with zipfile.ZipFile(EVIDENCE / "records.zip") as z:
        for root in range(20):
            plan = sealed(z, f"gpu01/plan-{root}")
            if i not in plan["spec"]["probe"]:
                continue
            k = plan["spec"]["probe"].index(i)
            tests = sealed(z, f"gpu01/test-{root}")["online"]
            print("Root", root, "probe map", i, "mode order normal / off")
            for key in ["probe", "post"]:
                p = program(plan["plans"]["online"][key][k])
                t = tests[key][k]
                print(key, p)
                print(*describe(p), sep="\n")
                print([terms[e] for e in t["ends"]], "ticks", t["ticks"], "joint success", t["J"])
            return
    raise ValueError("Not a probe ID")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", type=int)
    main(parser.parse_args().scenario)
