from ibench.kits.tensor_task import main

CASES = [(17, 4, 64, 32), (512, 16, 128, 128), (2048, 16, 128, 64)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 1239, verify=False))
