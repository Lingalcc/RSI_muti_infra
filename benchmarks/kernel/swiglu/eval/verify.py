from ibench.kits.tensor_task import main

CASES = [(5, 513), (32, 14336), (384, 8193), (2048, 6144)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 841815, verify=True))
