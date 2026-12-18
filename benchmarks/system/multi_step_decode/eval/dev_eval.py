from ibench.kits.tensor_task import main

CASES = [(1, 2, 0, 3, 32), (4, 8, 512, 8, 64), (2, 8, 2048, 5, 64)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 1324, verify=False))
