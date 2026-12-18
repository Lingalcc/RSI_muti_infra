from ibench.kits.tensor_task import main

CASES = [
    (2, 32, (7, 13, 2)),
    (4, 64, (128, 128, 128, 128, 128, 128, 128, 128)),
    (4, 64, (19, 37, 1024, 64, 12)),
]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 1290, verify=False))
