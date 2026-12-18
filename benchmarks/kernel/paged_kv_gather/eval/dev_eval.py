from ibench.kits.tensor_task import main

CASES = [(3, 5, 8, 2, 64), (16, 64, 16, 4, 64), (4, 256, 16, 4, 128)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 1273, verify=False))
