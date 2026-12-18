from ibench.kits.tensor_task import main

CASES = [(11, 3, 64, 48), (128, 32, 128, 128), (1025, 16, 96, 64), (3072, 24, 128, 96)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 841849, verify=True))
