from ibench.kits.tensor_task import main

CASES = [(2, 2, 0, 5, 32), (8, 4, 127, 12, 64), (2, 8, 1535, 7, 128), (4, 8, 4096, 8, 64)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 841934, verify=True))
