from ibench.kits.tensor_task import main

CASES = [
    (2, 32, (1, 15, 9, 17)),
    (8, 64, (64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64)),
    (4, 128, (31, 5, 256, 9, 1023, 127)),
    (4, 64, (1536, 33, 8, 24, 40, 16)),
]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 841900, verify=True))
