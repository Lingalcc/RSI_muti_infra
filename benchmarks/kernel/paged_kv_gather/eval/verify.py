from ibench.kits.tensor_task import main

CASES = [(4, 7, 8, 2, 32), (32, 32, 16, 4, 128), (8, 129, 32, 4, 64), (3, 384, 16, 8, 64)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 841883, verify=True))
