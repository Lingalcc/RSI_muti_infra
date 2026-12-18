from ibench.kits.tensor_task import main

CASES = [(37, 127), (2048, 1024), (128, 8192)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 1188, verify=False))
