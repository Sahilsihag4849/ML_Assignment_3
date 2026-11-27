"""Run selected assignment scripts in sequence from the repository root."""
import argparse
import subprocess
import sys

ORDER = ["q1_mlp.py", "q2_cnn_vs_mlp.py", "q3_autoencoders.py", "q4_svm_clustering.py"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", nargs="+", choices=["q1", "q2", "q3", "q4"], default=["q1", "q2", "q3", "q4"])
    args = parser.parse_args()
    mapping = dict(zip(["q1", "q2", "q3", "q4"], ORDER))
    for q in args.questions:
        script = mapping[q]
        print(f"\n===== Running {q.upper()} ({script}) =====", flush=True)
        subprocess.run([sys.executable, script], check=True)
    print("\nSelected experiments completed.")

if __name__ == "__main__":
    main()
